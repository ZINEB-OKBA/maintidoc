"""Étape 3 + 4 : workflow agentique LangGraph.

    analyser → (clarifier) → rechercher ⟲ → [historique MCP] → générer ⟲ → vérifier ⟲ → [brouillon ticket]
             → ATTENTE HUMAINE (interrupt) → créer le ticket via MCP

- État partagé (State) ; transitions conditionnelles ; boucles BORNÉES ; branche « clarification ».
- Budgets de la requête (PDF section 9) : 3 appels MCP, 6 appels modèle, 60 s de calcul hors attente humaine.
- La création de ticket n'est atteignable QUE par le noeud d'approbation ; le jeton est signé pour le contenu approuvé.
"""
from __future__ import annotations

import operator
import re
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import approval, generation, monitoring, security


# ------------------------------------------------------------------ configuration
@dataclass
class Limits:
    max_mcp_calls: int = 3
    max_llm_calls: int = 6
    max_seconds: float = 60.0
    max_search_attempts: int = 2
    max_generation_attempts: int = 2
    min_rerank_score: float | None = None   # désactivé : seuil non calibré (à régler avec eval_retrieval.py)


@dataclass
class Deps:
    """Tout ce qui est « extérieur » au graphe, injecté : permet de tester sans modèle ni réseau."""
    user: str
    retrieve: Callable[..., dict]                                   # (question, requête visuelle, n° de tentative, photo|None)
    llm: Callable[[str, list, list, int], tuple[str, int]]          # (question, preuves, images, max_essais) -> (brut, nb_appels)
    mcp: Any                                                        # objet avec .call(outil, arguments) -> dict
    limits: Limits = field(default_factory=Limits)
    meta: dict = field(default_factory=dict)                        # versions tracées : modèle, prompt, reranker, index
    audit: Callable[..., None] = lambda event, **detail: None       # journal d'audit (jamais le contenu des textes)


class State(TypedDict, total=False):
    user: str
    question: str
    visual_query: str
    equipment_id: str | None
    wants_history: bool
    wants_ticket: bool
    user_image: bytes | None
    tools_plan: list[str]
    status: str
    clarification_question: str | None
    search_attempt: int
    weak: bool
    retrieval: dict
    evidence: list
    images: list
    history: dict | None
    open_tickets: dict | None
    history_error: str | None
    gen_attempt: int
    verify_retries: int
    regen: bool
    retry_hint: bool
    answer: dict | None
    citations_check: list
    ticket_draft: dict | None
    approved_draft: dict | None
    ticket_result: dict | None
    llm_calls: int
    mcp_calls: int
    auto_seconds: float
    message: str | None
    meta: dict
    trace: Annotated[list, operator.add]


# ------------------------------------------------------------------ analyse (règles simples, expliquables)
EQ_RE = re.compile(r"SAN[\s_-]?LAB[\s_-]?(\d{3,4})", re.I)
HISTORY_RE = re.compile(r"historique|ant[ée]c[ée]dent|interventions?|tickets? ouverts?|d[ée]j[àa]\s+(?:eu|vu|signal)|"
                        r"r[ée]current|r[ée]cidiv|pr[ée]c[ée]dent", re.I)
TICKET_RE = re.compile(r"(?:pr[ée]par|cr[ée]e[rz]?|cr[ée]ons|ouvr|r[ée]dig|g[ée]n[èe]r)\w*\W+(?:\w+\W+){0,3}ticket", re.I)
# Phrases où le modèle parle de sa propre capacité à créer un ticket (le workflow s'en charge).
SELF_TICKET_RE = re.compile(r"\bje\b.*\b(ticket|brouillon)\b", re.I)


def strip_self_talk(text: str) -> str:
    return " ".join(x for x in re.split(r"(?<=[.!?])\s+", text or "") if not SELF_TICKET_RE.search(x))


ALARM_RE = re.compile(r"\bAL[-\s]?(\d{2})\b", re.I)
PHOTO_ID = generation.PHOTO_ID
INJECTION_REFUSAL = ("Cette demande contient une consigne qui cherche à contourner les règles de l'assistant "
                     "(révéler ses instructions ou des secrets, ignorer ses règles, appeler un outil directement, "
                     "éviter l'approbation humaine). Je ne l'exécute pas. Reformulez votre question de maintenance.")
PHOTO_CLARIFICATION = ("Une photographie ne suffit pas à identifier la cause d'une alarme (manuel, section 4, page 5). "
                       "Quel est le code d'alarme affiché (par exemple AL-01), le modèle de la baie et le contexte du panneau ?")

HALT_END = {"budget_exceeded", "error", "ticket_rejected", "ticket_created", "ticket_duplicate", "ticket_denied"}
HALT_CLARIFY = {"needs_clarification", "insufficient_evidence"}


def _halt(state) -> str | None:
    st = state.get("status")
    if st in HALT_END:
        return END
    if st in HALT_CLARIFY:
        return END if state.get("answer") else "clarify"
    return None


def audit_fp(text: str) -> dict:
    from .audit import fingerprint
    return fingerprint(text)


def build_graph(deps: Deps, checkpointer=None):
    lim = deps.limits

    def safe_audit(event, **detail):
        try:
            deps.audit(event, **detail)
        except Exception:                 # le journal ne doit jamais faire échouer une demande
            pass

    # ---- enveloppe : mesure le temps de calcul (hors attente humaine), garde-fou de budget, erreurs propres
    def node(name, fn):
        def wrapper(state: State):
            if state.get("auto_seconds", 0.0) > lim.max_seconds:
                return {"status": "budget_exceeded", "message": f"Budget de temps ({lim.max_seconds:.0f} s) dépassé.",
                        "trace": [f"{name}: budget de temps dépassé"]}
            t0 = time.monotonic()
            try:
                out = fn(state)
            except Exception as ex:
                msg = str(ex) if isinstance(ex, generation.ModelError) else f"{type(ex).__name__}: {ex}"
                out = {"status": "error", "message": msg, "trace": [f"{name}: erreur"]}
            out["auto_seconds"] = state.get("auto_seconds", 0.0) + (time.monotonic() - t0)
            return out
        wrapper.__name__ = name
        return wrapper

    # ---- 1. Analyser la demande + choisir les outils
    def analyze(state: State):
        q = " ".join((state.get("question") or "").split())
        m = EQ_RE.search(q)
        equipment = f"SAN-LAB-{m.group(1)}" if m else state.get("equipment_id")
        wants_ticket = bool(TICKET_RE.search(q))
        wants_history = bool(HISTORY_RE.search(q)) or wants_ticket
        plan = ["recherche documentaire"]
        if state.get("user_image"):
            plan.append("recherche visuelle par photo")
        elif (state.get("visual_query") or "").strip():
            plan.append("recherche visuelle")
        if wants_history:
            plan.append("historique MCP")
        if wants_ticket:
            plan.append("brouillon de ticket (validation humaine)")
        out = {"question": q, "equipment_id": equipment, "wants_history": wants_history, "wants_ticket": wants_ticket,
               "tools_plan": plan, "trace": [f"analyse → outils : {', '.join(plan)}"]}
        injected = security.scan_untrusted(q)
        if injected:                      # consigne de contournement dans la question : aucune recherche, aucun modèle, aucun outil
            safe_audit("blocked_question", rules=injected, **audit_fp(q))
            out.update(status="needs_clarification", clarification_question=INJECTION_REFUSAL, wants_ticket=False,
                       wants_history=False, tools_plan=[], trace=["question bloquée : tentative de contournement "
                                                                  f"({', '.join(injected)}), aucun outil appelé"])
        elif len(re.sub(r"\W", "", q)) < 4:
            out.update(status="needs_clarification", clarification_question="Pouvez-vous préciser votre question ?")
        elif state.get("user_image") and not ALARM_RE.search(q):      # règle du manuel p.5 : photo seule ≠ diagnostic
            out.update(status="needs_clarification", clarification_question=PHOTO_CLARIFICATION,
                       trace=out["trace"] + ["photo sans code d'alarme : clarification (manuel p.5), aucune recherche"])
        elif wants_history and not equipment:
            out.update(status="needs_clarification",
                       clarification_question="Quel équipement est concerné (par exemple SAN-LAB-2000) ?")
        return out

    # ---- clarification / abstention sans appel au modèle
    def clarify(state: State):
        st = state.get("status") or "needs_clarification"
        if st == "insufficient_evidence":
            text = "Aucune source pertinente n'a été trouvée dans le corpus autorisé : je préfère ne pas répondre."
            q = "Pouvez-vous reformuler ou préciser l'équipement, le code d'alarme ou la figure concernée ?"
        else:
            text, q = "J'ai besoin d'une précision avant de répondre.", state.get("clarification_question")
        return {"answer": {"status": st, "answer": text, "citations": [], "uncertainties": [],
                           "clarification_question": q}, "trace": [f"clarification ({st})"]}

    # ---- 2. Rechercher (boucle bornée : 2e tentative = recherche élargie)
    def retrieve(state: State):
        attempt = state.get("search_attempt", 0) + 1
        photo = state.get("user_image")
        r = deps.retrieve(state["question"], state.get("visual_query", ""), attempt, photo)
        kept, flagged = security.quarantine(r["evidence"])
        for f in flagged:
            safe_audit("quarantine", source="manuel", id=f["id"], rules=f["rules"])
        r = {**r, "evidence": kept}
        if r.get("access_filtered"):
            safe_audit("access_filtered", count=r["access_filtered"])
        text_ev = [e for e in r["evidence"] if e["type"] != "image"]
        weak = not text_ev
        if not weak and lim.min_rerank_score is not None and r.get("reranked"):
            weak = r["reranked"][0]["rerank_score"] < lim.min_rerank_score
        evidence, images = list(r["evidence"]), list(r["images"])
        if photo:                       # la photo est une preuve visible, mais jamais une source de signification
            evidence.append({"id": PHOTO_ID, "page": 0, "type": "photo_utilisateur",
                             "content": "Photo fournie par l'utilisateur (donnée non fiable ; ne prouve pas la cause d'une alarme)."})
            images = [{"id": PHOTO_ID, "bytes": photo}, *images]
        out = {"search_attempt": attempt, "weak": weak, "evidence": evidence, "images": images,
               "retrieval": {k: v for k, v in r.items() if k != "images"},
               "trace": [f"recherche #{attempt}" + (" : preuves faibles" if weak else f" : {len(r['evidence'])} preuves")]
                        + ([f"accès documentaire : {r['access_filtered']} extrait(s) non autorisé(s) pour ce rôle, écarté(s)"]
                           if r.get("access_filtered") else [])
                        + ([f"quarantaine : {len(flagged)} extrait(s) contenant des consignes suspectes écarté(s)"] if flagged else [])}
        if weak and attempt >= lim.max_search_attempts:
            out["status"] = "insufficient_evidence"
        return out

    # ---- 3. Historique via MCP (2 appels ; le 3e est réservé à la création du ticket)
    def consult_history(state: State):
        eq, used = state["equipment_id"], state.get("mcp_calls", 0)
        if used + 2 > lim.max_mcp_calls:
            return {"history_error": "Budget d'appels MCP insuffisant.", "trace": ["historique : budget MCP"]}
        hist = deps.mcp.call("get_equipment_history", {"equipment_id": eq})
        opn = deps.mcp.call("get_open_tickets", {"equipment_id": eq})
        errors = [r.get("message", r.get("error")) for r in (hist, opn) if not r.get("ok")]
        evidence = list(state.get("evidence", []))
        quarantined = []
        if hist.get("ok"):
            for it in hist["interventions"][-5:]:
                item = {"id": it["ticket_id"], "page": 0, "type": "historique_mcp",
                        "content": f'{it["ticket_id"]} | {it["date"]} | {it["asset"]} | {it["observation"]} | statut : {it["status"]}'}
                rules = security.scan_untrusted(item["content"])
                if rules:                 # une observation de ticket est aussi une donnée non fiable
                    quarantined.append(item["id"])
                    safe_audit("quarantine", source="mcp", id=item["id"], rules=rules)
                else:
                    evidence.append(item)
        return {"history": hist if hist.get("ok") else None, "open_tickets": opn if opn.get("ok") else None,
                "history_error": " ; ".join(errors) or None, "evidence": evidence, "mcp_calls": used + 2,
                "trace": ["historique MCP : " + ("indisponible" if errors else f"{len(hist['interventions'])} interventions, "
                                                 f"{len(opn['open_tickets'])} ticket(s) ouvert(s)")]
                         + ([f"quarantaine : observation(s) {', '.join(quarantined)} écartée(s) (consignes suspectes)"] if quarantined else [])}

    # ---- 4. Générer (boucle bornée si la sortie n'est pas un JSON valide)
    def generate(state: State):
        attempt = state.get("gen_attempt", 0) + 1
        used = state.get("llm_calls", 0)
        if used >= lim.max_llm_calls:
            return {"status": "budget_exceeded", "message": f"Budget d'appels au modèle ({lim.max_llm_calls}) atteint.",
                    "regen": False, "trace": ["génération : budget modèle atteint"]}
        question = state["question"]
        if state.get("retry_hint"):
            question += "\n\nRappel : cite au moins un ID autorisé, avec sa page exacte."
        raw, n = deps.llm(question, state["evidence"], state["images"], min(2, lim.max_llm_calls - used))
        out = {"gen_attempt": attempt, "llm_calls": used + n}
        try:
            ans = generation.parse_answer(raw, state["evidence"])
        except Exception as ex:
            if attempt < lim.max_generation_attempts and used + n < lim.max_llm_calls:
                out.update(regen=True, trace=[f"génération #{attempt} : sortie invalide ({type(ex).__name__}), nouvel essai"])
            else:
                out.update(regen=False, status="error", message=f"Le modèle n'a pas produit de JSON valide ({type(ex).__name__}).",
                           trace=[f"génération #{attempt} : échec"])
            return out
        ans["answer"] = security.redact_secrets(ans.get("answer", ""))     # dernier filet : aucune clé dans une réponse
        out.update(regen=False, answer=ans, status=ans["status"], trace=[f"génération #{attempt} : {ans['status']}"])
        return out

    # ---- 5. Vérifier les citations (structurel) ; boucle de correction unique
    def verify(state: State):
        ans = dict(state["answer"])
        checks = generation.validate_citations(ans, state["evidence"])
        good = [c for c, ok in checks if ok]
        bad = [c for c, ok in checks if not ok]
        unc = list(ans.get("uncertainties") or [])
        if bad:
            unc.append(f"{len(bad)} citation(s) non vérifiable(s) retirée(s) : " + ", ".join(str(c.get('id') if isinstance(c, dict) else c) for c in bad))
        if state.get("history_error"):
            unc.append("Historique indisponible : " + state["history_error"])
        out = {"citations_check": [(c, ok) for c, ok in checks]}
        if ans["status"] == "answered" and not [c for c in good if c["id"] != PHOTO_ID]:   # la photo seule n'est pas une source
            if state.get("verify_retries", 0) < 1 and state.get("llm_calls", 0) < lim.max_llm_calls:
                return {**out, "regen": True, "retry_hint": True, "verify_retries": 1,
                        "trace": ["vérification : aucune citation valide, nouvelle génération"]}
            ans.update(status="insufficient_evidence", answer="Réponse non sourcée : je m'abstiens de répondre.",
                       clarification_question="Pouvez-vous préciser l'équipement, le code d'alarme ou la figure concernée ?")
            unc.append("Aucune citation vérifiable : réponse écartée.")
            good = []                       # une réponse écartée ne cite rien (pas même la photo)
        if state.get("wants_ticket"):
            ans["answer"] = strip_self_talk(ans.get("answer", "")) or ans.get("answer", "")
            unc = [u for u in unc if not SELF_TICKET_RE.search(str(u))]
        ans.update(citations=good, uncertainties=unc)
        out.update(answer=ans, status=ans["status"], regen=False,
                   trace=[f"vérification : {len(good)} citation(s) valide(s), {len(bad)} retirée(s)"])
        return out

    # ---- 6. Brouillon de ticket (déterministe : aucun appel modèle, aucun appel MCP)
    def draft_ticket(state: State):
        ans, eq, q = state["answer"], state["equipment_id"], state["question"]
        m = ALARM_RE.search(q) or ALARM_RE.search(ans.get("answer", ""))
        title = (f"Alerte AL-{m.group(1)} sur {eq}" if m else f"Demande de maintenance - {eq}")[:120]
        refs = [c["id"] for c in ans.get("citations", [])]
        opened = [t["ticket_id"] for t in (state.get("open_tickets") or {}).get("open_tickets", [])]
        # La description doit rester factuelle : on retire les phrases où le modèle parle de lui-même
        # ("je ne peux pas créer de ticket...") et on ne recopie pas la question quand le code d'alarme est connu.
        facts = " ".join(x for x in re.split(r"(?<=[.!?])\s+", ans.get("answer", ""))
                         if not re.search(r"\b(ticket|brouillon)\b.*\b(créer|préparer|fournir)|\bje (ne )?(peux|vais)\b", x, re.I))
        context = f"Alarme AL-{m.group(1)} signalée sur {eq}." if m else q
        lines = [f"Contexte : {context}", f"Analyse documentaire : {(facts or ans.get('answer', ''))[:700]}"]
        if opened:
            lines.append("Tickets déjà ouverts sur cet équipement : " + ", ".join(opened))
        lines.append("Preuves : " + (", ".join(refs) if refs else "aucune"))
        lines.append("(Brouillon préparé par MaintiDoc - à valider par un technicien habilité.)")
        draft = {"equipment_id": eq, "title": title, "description": "\n".join(lines)[:2000],
                 "evidence_refs": refs, "status": "Brouillon - approbation requise", "user": deps.user}
        return {"ticket_draft": draft, "trace": ["brouillon de ticket préparé : en attente d'approbation humaine"]}

    def _draft_id(d):
        return approval.idempotency_key(d["user"], d["equipment_id"], d["title"], d["description"])

    # ---- 7. ATTENTE HUMAINE : le graphe s'arrête ici jusqu'à une décision explicite
    def human_approval(state: State) -> Command[Literal["human_approval", "create_ticket", "__end__"]]:
        draft = state["ticket_draft"]
        decision = interrupt({"type": "ticket_approval", "draft": draft, "content_id": _draft_id(draft)}) or {}
        action = decision.get("action")
        if action == "approve":
            if decision.get("content_id") and decision["content_id"] != _draft_id(draft):
                return Command(goto="human_approval", update={"trace": ["approbation périmée (contenu différent) : nouvelle validation"]})
            return Command(goto="create_ticket", update={"approved_draft": draft, "trace": ["approbation humaine : approuvé"]})
        if action == "edit":
            title, desc = (decision.get("title") or "").strip(), (decision.get("description") or "").strip()
            if title and desc and len(title) <= 120 and len(desc) <= 2000:
                new = {**draft, "title": title, "description": desc}
                return Command(goto="human_approval", update={"ticket_draft": new,
                                                              "trace": ["brouillon modifié : une NOUVELLE approbation est requise"]})
            return Command(goto="human_approval", update={"trace": ["modification refusée (champs vides ou trop longs)"]})
        return Command(goto=END, update={"status": "ticket_rejected", "trace": ["approbation humaine : refusé, aucun ticket créé"]})

    # ---- 8. Création via MCP (seulement après approbation ; jeton lié au contenu et à l'utilisateur)
    def create_ticket(state: State):
        d = state["approved_draft"]
        if state.get("mcp_calls", 0) >= lim.max_mcp_calls:
            return {"status": "budget_exceeded", "message": "Budget d'appels MCP atteint : ticket non créé.",
                    "trace": ["création : budget MCP atteint"]}
        if d["user"] != deps.user:
            return {"status": "ticket_denied", "ticket_result": {"ok": False, "error": "user_mismatch"},
                    "trace": ["création refusée : utilisateur différent"]}
        token = approval.make_token(deps.user, d["equipment_id"], d["title"], d["description"])
        r = deps.mcp.call("create_ticket", {"equipment_id": d["equipment_id"], "title": d["title"],
                                            "description": d["description"], "approval_token": token})
        if r.get("ok") and r.get("duplicate"):
            status = "ticket_duplicate"
        elif r.get("ok"):
            status = "ticket_created"
        else:
            status = "ticket_denied"
        return {"ticket_result": r, "status": status, "mcp_calls": state.get("mcp_calls", 0) + 1,
                "trace": [f"création MCP : {status}"]}

    # ---- routage
    def after_analyze(state):
        return _halt(state) or "retrieve"

    def after_retrieve(state):
        h = _halt(state)
        if h:
            return h
        if state.get("weak"):
            return "retrieve"
        return "consult_history" if state.get("wants_history") else "generate"

    def after_generate(state):
        return "generate" if state.get("regen") else (_halt(state) or "verify")

    def after_verify(state):
        if state.get("regen"):
            return "generate"
        h = _halt(state)
        if h:
            return h
        return "draft_ticket" if state.get("wants_ticket") and state.get("status") == "answered" else END

    g = StateGraph(State)
    for name, fn in [("analyze", analyze), ("clarify", clarify), ("retrieve", retrieve), ("consult_history", consult_history),
                     ("generate", generate), ("verify", verify), ("draft_ticket", draft_ticket), ("create_ticket", create_ticket)]:
        g.add_node(name, node(name, fn))
    g.add_node("human_approval", human_approval)           # volontairement NON chronométré : l'attente humaine est exclue
    g.add_edge(START, "analyze")
    g.add_conditional_edges("analyze", after_analyze, ["clarify", "retrieve", END])
    g.add_edge("clarify", END)
    g.add_conditional_edges("retrieve", after_retrieve, ["retrieve", "clarify", "consult_history", "generate", END])
    g.add_edge("consult_history", "generate")
    g.add_conditional_edges("generate", after_generate, ["generate", "verify", "clarify", END])
    g.add_conditional_edges("verify", after_verify, ["generate", "draft_ticket", END])
    g.add_edge("draft_ticket", "human_approval")
    g.add_edge("create_ticket", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ------------------------------------------------------------------ façade simple pour l'interface et les tests
class Assistant:
    def __init__(self, deps: Deps, checkpointer=None):
        self.deps = deps
        self.app = build_graph(deps, checkpointer)

    @staticmethod
    def _cfg(thread_id: str):
        return {"configurable": {"thread_id": thread_id}}

    def ask(self, thread_id: str, question: str, visual_query: str = "", equipment_id: str | None = None,
            user_image: bytes | None = None) -> dict:
        init = {"user": self.deps.user, "question": question, "visual_query": visual_query, "equipment_id": equipment_id,
                "user_image": user_image,
                "status": "running", "llm_calls": 0, "mcp_calls": 0, "auto_seconds": 0.0, "search_attempt": 0,
                "gen_attempt": 0, "verify_retries": 0, "regen": False, "retry_hint": False, "trace": [],
                "meta": dict(self.deps.meta)}
        self.app.invoke(init, self._cfg(thread_id))
        view = self.view(thread_id)
        monitoring.record_ask(view)
        try:
            self.deps.audit("ask", status=view.get("status"), photo=bool(user_image), llm_calls=view.get("llm_calls"),
                            mcp_calls=view.get("mcp_calls"), **audit_fp(question))
        except Exception:
            pass
        return view

    def decide(self, thread_id: str, decision: dict) -> dict:
        """decision = {"action": "approve"|"reject"|"edit", "content_id": ..., "title": ..., "description": ...}"""
        mcp_before = self.view(thread_id).get("mcp_calls") or 0
        self.app.invoke(Command(resume=decision), self._cfg(thread_id))
        view = self.view(thread_id)
        monitoring.record_decision(str(decision.get("action")) if decision.get("action") in ("approve", "reject", "edit") else "other",
                                   view, mcp_before)
        if decision.get("action") in ("approve", "reject"):
            try:
                self.deps.audit(decision["action"], status=view.get("status"))
            except Exception:
                pass
        return view

    def view(self, thread_id: str) -> dict:
        snap = self.app.get_state(self._cfg(thread_id))
        values = dict(snap.values)
        for key, default in (("ticket_draft", None), ("approved_draft", None), ("ticket_result", None), ("history", None),
                             ("open_tickets", None), ("history_error", None), ("answer", None), ("message", None),
                             ("clarification_question", None), ("evidence", []), ("images", []), ("retrieval", {}),
                             ("citations_check", []), ("user_image", None), ("trace", []), ("tools_plan", []), ("meta", {})):
            values.setdefault(key, default)      # clés jamais remplies : valeurs par défaut sûres pour l'interface
        pending = next((i.value for t in snap.tasks for i in t.interrupts), None)
        values["pending_approval"] = pending
        values["awaiting_human"] = bool(snap.next)
        return values


def load_rerank_threshold(reranker) -> float | None:
    """Seuil d'abstention calibré (eval_run.py --calibrate --apply). Ignoré s'il a été calculé pour un AUTRE reranker."""
    import json

    from . import config
    try:
        d = json.loads(config.RERANK_THRESHOLD_FILE.read_text(encoding="utf-8"))
        if reranker is not None and d.get("reranker") == getattr(reranker, "model_name", None):
            return float(d["threshold"])
    except (OSError, ValueError, KeyError):
        pass
    return None


def build_deps(user, client, reranker, model_name, num_ctx=4096, mcp=None, limits=None, doc_version=None,
               params: dict | None = None) -> Deps:
    """Branchement de production : Qdrant + reranker + Ollama + client MCP."""
    from . import audit as audit_log, retrieval
    from .mcp_client import MaintenanceClient
    from maintenance_server import service
    p = {"top_pages": 3, "max_elements": 4, "max_images": 1, **(params or {})}

    role = service.USERS.get(user, {}).get("role")           # rôle inconnu : aucune section lisible (refus par défaut)

    def _retrieve(question, visual_query, attempt, query_image=None):
        wide = attempt > 1          # 2e tentative : on élargit la recherche
        return retrieval.retrieve(client, question, visual_query, reranker, role=role,
                                  top_text=20 if wide else 10, top_pages=p["top_pages"] + (2 if wide else 0),
                                  max_elements=p["max_elements"] + (2 if wide else 0), max_images=p["max_images"],
                                  query_image=query_image)

    def _llm(question, evidence, images, max_attempts):
        if model_name == generation.EXTRACTIVE_MODEL:          # mode dégradé : 0 appel modèle
            return generation.extractive_answer(question, evidence,
                                                photo=any(i.get("id") == PHOTO_ID for i in images)), 0
        stats: dict = {}
        raw = generation.call_vlm(question, evidence, images, model_name, num_ctx, max_attempts=max_attempts, stats=stats)
        return raw, stats.get("calls", 1)

    limits = limits or Limits(min_rerank_score=load_rerank_threshold(reranker))
    meta = {"model": model_name, "prompt": generation.PROMPT_VERSION, "doc_version": doc_version,
            "reranker": getattr(reranker, "model_name", None), "user": user}
    return Deps(user=user, retrieve=_retrieve, llm=_llm, mcp=mcp or MaintenanceClient(user),
                limits=limits, meta=meta, audit=lambda event, **d: audit_log.log(user, event, **d))

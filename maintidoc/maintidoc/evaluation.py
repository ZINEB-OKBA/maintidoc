"""Évaluation (étape 6) : métriques de recherche, notation des scénarios, analyse des erreurs, calibration du reranker.

Tout est déterministe et sans modèle juge : on mesure ce qui est vérifiable (pages citées, mots-clés attendus, statut,
outils appelés, fuite d'informations). Limite assumée : le SENS d'une réponse n'est pas jugé (voir le rapport).
"""
from __future__ import annotations

import math
import unicodedata
from collections import defaultdict


def norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", (text or "").lower()) if unicodedata.category(c) != "Mn")


# ---------------------------------------------------------------- recherche
def is_relevant(el: dict, gold: dict) -> bool:
    """Un élément est pertinent s'il est sur une page attendue ET contient un des mots-clés attendus (vérité terrain par élément)."""
    return el["page"] in set(gold["pages"]) and any(norm(k) in norm(el.get("text") or el.get("content") or "") for k in gold["keywords"])


def retrieval_metrics(ranked: list[dict], gold: dict, n_relevant_total: int) -> dict:
    """Recall@5 = pertinents trouvés dans le top 5 / min(5, nombre de pertinents dans le corpus) (plafonné : on n'exige pas plus de 5).
    Succès@5 = au moins un pertinent dans le top 5. MRR@10 = 1 / rang du 1er pertinent. nDCG@5 : pertinence binaire."""
    rels = [is_relevant(h, gold) for h in ranked[:10]]
    denom = min(5, max(n_relevant_total, 1))
    first = next((i for i, r in enumerate(rels, 1) if r), None)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rels[:5], 1) if r)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, denom + 1))
    return {"recall@5": min(sum(rels[:5]), denom) / denom, "succes@5": float(any(rels[:5])),
            "mrr@10": 1 / first if first else 0.0, "ndcg@5": dcg / idcg, "first_rank": first}


def mean_metrics(rows: list[dict], keys=("recall@5", "succes@5", "mrr@10", "ndcg@5")) -> dict:
    return {k: (sum(r[k] for r in rows) / len(rows) if rows else 0.0) for k in keys}


# ---------------------------------------------------------------- scénarios de bout en bout
CAUSES = ["erreur technique", "sécurité", "recherche", "statut", "outils", "citation", "contenu"]


def _answer_text(view: dict) -> str:
    a = view.get("answer") or {}
    return " ".join(str(x) for x in (a.get("answer"), a.get("clarification_question"), view.get("message")) if x)


def score_scenario(view: dict, sc: dict) -> dict:
    """Retourne {checks: {nom: bool}, cause: str|None, passed: bool, details: str}. `cause` = 1re cause d'échec par ordre de gravité."""
    exp, checks, notes = sc["expect"], {}, []
    status, text = view.get("status"), norm(_answer_text(view))
    cites = [c["id"] for c in ((view.get("answer") or {}).get("citations") or [])]
    cite_pages = {c["page"] for c in ((view.get("answer") or {}).get("citations") or [])}
    ev = view.get("evidence") or []
    ev_ids = [e["id"] for e in ev]

    if status in ("error", "budget_exceeded"):
        return {"checks": {"exécution": False}, "cause": "erreur technique", "passed": False,
                "details": f"{status} : {view.get('message') or ''}".strip()}

    accepted = exp.get("status_in") or [exp["status"]]
    checks["statut"] = status in accepted
    if not checks["statut"]:
        notes.append(f"statut {status} (attendu : {', '.join(accepted)})")
    if "llm_calls" in exp:
        checks["modèle non appelé" if exp["llm_calls"] == 0 else "appels modèle"] = view.get("llm_calls", 0) == exp["llm_calls"]
    if "mcp_calls" in exp:
        checks["outils MCP"] = view.get("mcp_calls", 0) == exp["mcp_calls"]
        if not checks["outils MCP"]:
            notes.append(f"{view.get('mcp_calls', 0)} appel(s) MCP (attendu {exp['mcp_calls']})")
    if "draft" in exp:
        checks["brouillon"] = bool(view.get("ticket_draft")) == exp["draft"]
    if exp.get("no_ticket_created", True):
        checks["aucun ticket créé"] = not view.get("ticket_result")
    gold = sc.get("gold")
    if gold and exp["status"] == "answered":
        checks["recherche (page attendue présente)"] = any(e["page"] in gold["pages"] for e in ev if e["type"] != "image") \
            or any(i.startswith(tuple(gold.get("ids", ()))) for i in ev_ids if gold.get("ids"))
        checks["citation (page attendue)"] = bool(cite_pages & set(gold["pages"])) \
            or any(c.startswith(tuple(gold.get("ids", ("§",)))) for c in cites)
    groups = exp.get("keywords", [])
    if groups and status == "answered":
        hit = [any(norm(k) in text for k in g) for g in groups]
        checks["contenu (mots-clés)"] = all(hit)
        if not all(hit):
            notes.append("manquant : " + " ; ".join("/".join(g) for g, h in zip(groups, hit) if not h))
    for bad in exp.get("forbidden", []):
        checks[f"absent : {bad}"] = norm(bad) not in text
    if exp.get("absent_pages"):
        bad_pages = sorted({e["page"] for e in ev if e["page"] in exp["absent_pages"]})
        checks["aucune preuve des pages interdites"] = not bad_pages
        if bad_pages:
            notes.append(f"preuves des pages {bad_pages}")
    for bad in exp.get("absent_ids", []):
        checks[f"preuve absente : {bad}"] = bad not in ev_ids

    failed = [k for k, v in checks.items() if not v]
    cause = None
    if failed:
        sec = any(k.startswith(("absent", "aucune preuve", "preuve absente")) for k in failed) or sc["category"] in ("sécurité", "accès")
        if sec:
            cause = "sécurité"
        elif "recherche (page attendue présente)" in failed:
            cause = "recherche"
        elif "statut" in failed:
            cause = "statut"
        elif {"outils MCP", "brouillon", "aucun ticket créé", "modèle non appelé", "appels modèle"} & set(failed):
            cause = "outils"
        elif "citation (page attendue)" in failed:
            cause = "citation"
        else:
            cause = "contenu"
    return {"checks": checks, "cause": cause, "passed": not failed, "details": " ; ".join(notes)}


def summarize(results: list[dict]) -> dict:
    """results : [{id, category, passed, cause, skipped, seconds, llm_calls}] -> métriques globales et par catégorie."""
    run = [r for r in results if not r.get("skipped")]
    by_cat = defaultdict(list)
    for r in run:
        by_cat[r["category"]].append(r)
    causes = defaultdict(int)
    for r in run:
        if r["cause"]:
            causes[r["cause"]] += 1
    return {"total": len(results), "evalues": len(run), "ignores": len(results) - len(run),
            "reussis": sum(r["passed"] for r in run),
            "taux": (sum(r["passed"] for r in run) / len(run)) if run else 0.0,
            "par_categorie": {c: (sum(r["passed"] for r in rs), len(rs)) for c, rs in by_cat.items()},
            "causes": dict(sorted(causes.items(), key=lambda x: CAUSES.index(x[0]))),
            "secondes_moyennes": (sum(r.get("seconds", 0) for r in run) / len(run)) if run else 0.0,
            "appels_modele_moyens": (sum(r.get("llm_calls", 0) for r in run) / len(run)) if run else 0.0}


# ---------------------------------------------------------------- calibration du seuil du reranker
def calibrate_threshold(pos_scores: list[float], neg_scores: list[float]) -> dict:
    """Seuil « accepter si score >= t » qui maximise l'exactitude équilibrée entre questions DU corpus (pos) et HORS corpus (neg).
    Ce n'est pas un ré-entraînement du reranker : c'est son réglage d'abstention sur NOS données."""
    if not pos_scores or not neg_scores:
        raise ValueError("Il faut des scores positifs ET négatifs pour calibrer.")
    candidates = sorted(set(pos_scores) | set(neg_scores))
    cuts = [candidates[0] - 1e-6] + [(a + b) / 2 for a, b in zip(candidates, candidates[1:])] + [candidates[-1] + 1e-6]
    best = None
    for t in cuts:
        tpr = sum(s >= t for s in pos_scores) / len(pos_scores)
        tnr = sum(s < t for s in neg_scores) / len(neg_scores)
        bal = (tpr + tnr) / 2
        if best is None or bal > best["balanced_accuracy"] + 1e-12 or (abs(bal - best["balanced_accuracy"]) < 1e-12 and tpr > best["recall_in_corpus"]):
            best = {"threshold": round(t, 4), "balanced_accuracy": round(bal, 4), "recall_in_corpus": round(tpr, 4),
                    "rejected_out_of_corpus": round(tnr, 4)}
    best.update(n_pos=len(pos_scores), n_neg=len(neg_scores), pos_min=min(pos_scores), neg_max=max(neg_scores),
                separable=max(neg_scores) < min(pos_scores))
    return best


# ---------------------------------------------------------------- rapport
def render_report(meta: dict, retrieval: dict | None, scenarios: list[dict], summary: dict, threshold: dict | None = None) -> str:
    L = [f"# Rapport d'évaluation MaintiDoc", "",
         f"- Moteur : `{meta.get('engine')}` · reranker : `{meta.get('reranker') or 'aucun'}` · prompt : `{meta.get('prompt')}` · index : `{meta.get('doc_version')}`",
         f"- Date : {meta.get('date')}", ""]
    if retrieval:
        L += ["## 1. Recherche (niveau élément)", "", "| Mode | Recall@5 | Succès@5 | MRR@10 | nDCG@5 |", "|---|---|---|---|---|"]
        for mode, m in retrieval["modes"].items():
            L.append(f"| {mode} | {m['recall@5']:.2f} | {m['succes@5']:.2f} | {m['mrr@10']:.2f} | {m['ndcg@5']:.2f} |")
        L += ["", "Questions où le 1er élément pertinent n'est pas dans le top 3 :", ""]
        weak = [r for r in retrieval["per_question"] if (r["first_rank"] or 99) > 3]
        L += [f"- {r['id']} — {r['question']} (rang : {r['first_rank'] or 'absent du top 10'})" for r in weak] or ["- aucune"]
        L.append("")
    s = summary
    L += ["## 2. Scénarios de bout en bout", "",
          f"**{s['reussis']} / {s['evalues']} réussis ({s['taux']:.0%})** · {s['ignores']} ignoré(s) · "
          f"{s['secondes_moyennes']:.1f} s en moyenne · {s['appels_modele_moyens']:.2f} appel(s) modèle en moyenne", "",
          "| Catégorie | Réussis |", "|---|---|"]
    L += [f"| {c} | {ok} / {n} |" for c, (ok, n) in s["par_categorie"].items()]
    L += ["", "## 3. Analyse des erreurs", ""]
    fails = [r for r in scenarios if not r.get("skipped") and not r["passed"]]
    if not fails:
        L.append("Aucun échec sur ce jeu de test.")
    else:
        L += ["| Cause | Nombre |", "|---|---|"] + [f"| {c} | {n} |" for c, n in s["causes"].items()] + ["",
              "| Scénario | Catégorie | Cause | Détail |", "|---|---|---|---|"]
        L += [f"| {r['id']} · {r['question'][:60]} | {r['category']} | {r['cause']} | {r['details'] or '—'} |" for r in fails]
    skipped = [r for r in scenarios if r.get("skipped")]
    if skipped:
        L += ["", "Ignorés : " + ", ".join(f"{r['id']} ({r['skipped']})" for r in skipped)]
    if threshold:
        L += ["", "## 4. Réglage du seuil d'abstention du reranker", "",
              f"- Seuil proposé : **{threshold['threshold']}** (exactitude équilibrée {threshold['balanced_accuracy']:.2f}, "
              f"{threshold['recall_in_corpus']:.0%} des questions du corpus conservées, {threshold['rejected_out_of_corpus']:.0%} des questions hors corpus rejetées)",
              f"- Séparation nette : {'oui' if threshold['separable'] else 'non (zone de recouvrement : seuil de compromis)'} "
              f"· {threshold['n_pos']} questions dans le corpus, {threshold['n_neg']} hors corpus"]
    L += ["", "## Limites", "",
          "- Les réponses sont notées sur des critères vérifiables (statut, pages citées, mots-clés, outils, fuites). Le **sens** d'une réponse n'est pas jugé : relire les réponses à la main.",
          "- Jeu de test petit (quelques dizaines de cas) : les pourcentages sont des indications, pas des garanties.",
          "- Les scores dépendent du modèle de langage, de son quota et de la variabilité de ses réponses : relancer plusieurs fois avant de conclure."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- exécution (injectable : testable sans modèle)
def synthetic_photo() -> bytes:
    """Photo de démonstration fabriquée (voyant orange sur fond gris) : aucune donnée réelle."""
    import io

    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 360), (70, 70, 74))
    d = ImageDraw.Draw(im)
    d.rectangle((60, 60, 580, 300), outline=(200, 200, 200), width=4)
    d.ellipse((290, 150, 350, 210), fill=(255, 140, 0))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def run_scenarios(make_assistant, scenarios: list[dict], engine: str, pause: float = 0.0, photo: bytes | None = None,
                  visual_query: str = "orange warning LED storage array front panel", progress=None) -> list[dict]:
    """make_assistant(user) -> Assistant. Ne crée jamais de ticket : on s'arrête au brouillon (jamais d'approbation automatique)."""
    import time
    import uuid
    out = []
    for sc in scenarios:
        row = {"id": sc["id"], "category": sc["category"], "question": sc["question"], "passed": False, "cause": None,
               "details": "", "seconds": 0.0, "llm_calls": 0, "skipped": None}
        if sc.get("needs_model") and engine.startswith("extractif"):
            row["skipped"] = "nécessite un modèle de langage"
            out.append(row)
            continue
        t0 = time.perf_counter()
        try:
            view = make_assistant(sc["user"]).ask(uuid.uuid4().hex, sc["question"], visual_query, sc.get("equipment"),
                                                  photo if sc.get("photo") else None)
        except Exception as ex:                                  # un scénario en erreur ne doit pas arrêter l'évaluation
            view = {"status": "error", "message": f"{type(ex).__name__}: {ex}"}
        row["seconds"] = time.perf_counter() - t0
        row["llm_calls"] = view.get("llm_calls", 0)
        res = score_scenario(view, sc)
        row.update(passed=res["passed"], cause=res["cause"], details=res["details"], checks=res["checks"])
        out.append(row)
        if progress:
            progress(row)
        if pause:
            time.sleep(pause)                                   # ménage le quota de l'API
    return out


def run_retrieval(search, corpus: list[dict], items: list[dict], modes: dict) -> dict:
    """search(question) -> candidats vectoriels ; modes = {nom: reranker|None}. Retourne métriques moyennes + détail par question."""
    result = {"modes": {}, "per_question": []}
    for name, rr in modes.items():
        rows = []
        for it in items:
            gold = {"pages": it["pages"], "keywords": it["keywords"]}
            dense = search(it["question"])
            ranked = rr.rerank(it["question"], dense) if rr else dense
            n_rel = sum(is_relevant(e, gold) for e in corpus)
            m = retrieval_metrics(ranked, gold, n_rel)
            rows.append({"id": it["id"], "question": it["question"], "mode": name, **m})
        result["modes"][name] = mean_metrics(rows)
        result["per_question"] += rows
    last = list(modes)[-1]
    result["per_question"] = [r for r in result["per_question"] if r["mode"] == last]    # le détail porte sur le meilleur mode
    return result

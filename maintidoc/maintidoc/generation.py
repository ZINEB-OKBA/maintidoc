"""Génération de la réponse : prompt versionné (LangChain), moteurs Ollama (local ou :cloud) / Groq (API) / extractif,
sortie validée par un schéma Pydantic, vérification structurelle des citations."""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Literal

import yaml
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator

from . import config, security

PROMPT_VERSION = "answer_v3"
EXTRACTIVE_MODEL = "extractif (sans modèle)"     # mode dégradé : cite des extraits, aucun modèle de langage
GROQ_PREFIX = "groq:"                            # « groq:<modèle> » route la requête vers l'API Groq
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"          # modèle vision + JSON listé par la doc Groq (à revérifier le jour J)
GROQ_MAX_IMAGES = 3                              # limite de ce modèle d'après la doc
PHOTO_ID = "PHOTO-UTILISATEUR"


def load_prompt(version: str = PROMPT_VERSION) -> dict:
    return yaml.safe_load((config.ROOT / "prompts" / f"{version}.yaml").read_text(encoding="utf-8"))


class ModelError(RuntimeError):
    """Erreur du modèle, déjà expliquée en français (quota, modèle retiré, clé absente, Ollama éteint...)."""


# ---------- Messages d'erreur expliqués ----------
def explain_model_error(ex: Exception, model: str) -> str:
    """Erreurs Ollama."""
    code, text = getattr(ex, "status_code", None), str(ex)
    if code == 402:
        return (f"Quota ou crédits Ollama Cloud épuisés (402) pour « {model} » : choisis un modèle local "
                "(ex. qwen3.5:latest), ou règle ton compte sur https://ollama.com/plans.")
    if code == 410:
        return f"Le modèle « {model} » a été retiré par Ollama (410) : choisis-en un autre ({text[:160]})."
    if code in (401, 403):
        return "Non connecté à Ollama Cloud (401/403) : lance « ollama signin »."
    if code == 404:
        return f"Modèle « {model} » introuvable : vérifie « ollama list » ou lance « ollama pull {model} »."
    if code == 500 and ("allocate" in text or "memory" in text.lower()):
        return (f"Mémoire insuffisante pour charger « {model} » : ferme les autres applications, "
                "choisis un modèle plus petit, ou utilise Groq / le mode extractif.")
    if isinstance(ex, ConnectionError) or "connect" in text.lower():
        return "Ollama ne répond pas : lance l'application Ollama (http://127.0.0.1:11434), puis réessaie."
    return f"{type(ex).__name__}: {text[:300]}"


def explain_groq_error(status: int, body: str, model: str) -> str:
    low = (body or "").lower()
    if status == 401:
        return "Clé API Groq refusée (401) : vérifie GROQ_API_KEY (clé créée sur console.groq.com)."
    if status == 403:
        return "Accès Groq refusé (403) : vérifie les droits de la clé ou de l'organisation."
    if status == 404 or "decommission" in low or "does not exist" in low or "model_not_found" in low:
        return f"Modèle Groq « {model} » introuvable ou retiré ({status}) : vérifie le nom sur console.groq.com/docs/models."
    if status == 413:
        return "Requête trop volumineuse pour Groq (413) : réduis le nombre ou la taille des images."
    if status == 429:
        return "Limite de débit ou de quota Groq atteinte (429) : attends un peu, ou vérifie ton forfait sur console.groq.com."
    if status >= 500:
        return f"Groq est momentanément indisponible ({status}) : réessaie dans un instant."
    return f"Groq a refusé la requête ({status}) : {(body or '')[:200]}"


# ---------- Sortie structurée ----------
class Citation(BaseModel):
    id: str
    page: int


class AssistantAnswer(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None

    @model_validator(mode="after")
    def _answered_needs_text(self):
        if self.status == "answered" and not self.answer.strip():
            raise ValueError("status=answered mais réponse vide")
        return self


def parse_json(raw: str) -> dict:
    """Parse un objet JSON complet, y compris dans un bloc ```json ... ``` (comme le notebook du prof)."""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()   # raisonnement éventuel du modèle
    if raw.startswith("```"):
        lines = raw.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("La réponse doit être un objet JSON.")
    return obj


def parse_answer(raw: str, evidence: list[dict]) -> dict:
    """JSON -> citations normalisées -> validation Pydantic. Lève ValueError (ou ValidationError) si invalide."""
    obj = parse_json(raw)
    pages = {e["id"]: e["page"] for e in evidence}
    cites = []
    for c in obj.get("citations") or []:
        if isinstance(c, str):                       # le modèle donne parfois seulement l'id
            c = {"id": c, "page": pages.get(c, -1)}
        if isinstance(c, dict) and "id" in c:
            c = {"id": str(c["id"]), "page": c.get("page", pages.get(str(c["id"]), -1))}
        cites.append(c)
    obj["citations"] = cites
    return AssistantAnswer.model_validate(obj).model_dump()


def validate_citations(response: dict, evidence: list[dict]):
    """Structurel uniquement : l'id existe-t-il dans les preuves transmises, à la bonne page ?"""
    valid = {(e["id"], e["page"]) for e in evidence}
    return [(c, isinstance(c, dict) and (c.get("id"), c.get("page")) in valid) for c in response.get("citations", [])]


# ---------- Mode extractif (sans modèle) ----------
_ID_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def extractive_answer(question: str, evidence: list[dict], max_items: int = 2, photo: bool = False) -> str:
    """Réponse SANS modèle : cite telles quelles les meilleures preuves. Mode dégradé, étiqueté comme tel.
    Priorité à la LIGNE de tableau qui contient l'identifiant demandé (AL-01, INC-104...), plus précise qu'une page."""
    docs = [e for e in evidence if e["type"] not in ("image", "historique_mcp", "photo_utilisateur")]
    hist = [e for e in evidence if e["type"] == "historique_mcp"][-2:]
    idents = {m for m in _ID_RE.findall(question.upper()) if any(ch.isdigit() for ch in m)}   # « SAN-LAB » seul : trop vague

    def has_ident(e):
        return any(i in e["content"].upper() for i in idents)

    rows = [e for e in docs if e["type"] == "ligne_tableau" and has_ident(e)]
    if rows:
        chosen = rows[:max_items]
    else:
        prio = {"ligne_tableau": 0, "tableau": 1, "texte": 2}
        chosen = sorted(docs, key=lambda e: (not has_ident(e), prio.get(e["type"], 3)))[:max_items]   # tri stable

    def excerpt(text: str, n: int = 320) -> str:
        t = " ".join(text.split())
        return t if len(t) <= n else t[:n].rstrip() + "…"

    if not chosen:
        return json.dumps({"status": "insufficient_evidence", "answer": "", "citations": [], "uncertainties": [],
                           "clarification_question": None})
    lines = ["Mode extractif (sans modèle de langage) : extraits du manuel les plus pertinents."]
    lines += [f"- {e['id']} (page {e['page']}) : {excerpt(e['content'])}" for e in chosen]
    if hist:
        lines.append("Historique lié : " + " ; ".join(excerpt(e["content"], 140) for e in hist))
    unc = ["Mode extractif : aucune interprétation par un modèle, vérifier les extraits.",
           "Les images ne sont pas analysées dans ce mode."]
    if photo:
        unc.append("Photo reçue mais non analysée (mode extractif) : une photographie ne suffit pas à identifier "
                   "la cause d'une alarme (manuel, page 5).")
    return json.dumps({
        "status": "answered", "answer": "\n".join(lines),
        "citations": [{"id": e["id"], "page": e["page"]} for e in [*chosen, *hist]],
        "uncertainties": unc, "clarification_question": None}, ensure_ascii=False)


# ---------- Construction des messages ----------
def build_messages(question: str, evidence: list[dict], images: list[dict], version: str = PROMPT_VERSION) -> list[dict]:
    p = load_prompt(version)
    allowed = [{"id": e["id"], "page": e["page"], "type": e["type"]} for e in evidence]
    evidence_text = "\n\n".join(f'[{e["id"]} | page {e["page"]} | {e["type"]}]\n{security.fence(e["content"])}' for e in evidence)
    prompt = ChatPromptTemplate.from_messages([SystemMessage(content=p["system"]), ("human", p["human"])])
    msgs = prompt.format_messages(question=question, evidence=evidence_text,
                                  allowed=json.dumps(allowed, ensure_ascii=False))
    out = [{"role": "system" if m.type == "system" else "user", "content": m.content} for m in msgs]
    if images:
        out[-1]["images"] = [im["bytes"] for im in images]
    return out


# ---------- Moteur Ollama ----------
def _chat(client, model, messages, num_ctx, num_predict):
    kwargs = dict(model=model, messages=messages, format="json",
                  options={"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0})
    if not model.endswith(":cloud"):
        kwargs["keep_alive"] = "0s"          # libère la RAM après chaque réponse (PC 16 Go)
    try:
        return client.chat(think=False, **kwargs)   # Qwen « réfléchit » par défaut : on coupe, sinon contenu vide
    except Exception as ex:
        if "think" in str(ex).lower():              # modèle sans mode thinking : on réessaie sans le paramètre
            return client.chat(**kwargs)
        raise


# ---------- Moteur Groq (API compatible OpenAI) ----------
def _http_post(url, headers, payload, timeout):
    import httpx
    return httpx.post(url, headers=headers, json=payload, timeout=timeout)


def _redact(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def _to_openai_messages(messages: list[dict]) -> list[dict]:
    """Messages au format Ollama -> format OpenAI/Groq (images en data URL JPEG, 3 maximum)."""
    from .photo import to_jpeg
    out = []
    for m in messages:
        imgs = m.get("images") or []
        if not imgs:
            out.append({"role": m["role"], "content": m["content"]})
            continue
        parts = [{"type": "text", "text": m["content"]}]
        for raw in imgs[:GROQ_MAX_IMAGES]:
            b64 = base64.b64encode(to_jpeg(raw)).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        out.append({"role": m["role"], "content": parts})
    return out


def groq_chat(model: str, messages: list[dict], num_predict: int, timeout: float = 90.0) -> str:
    """Un appel à l'API Groq. La clé vient UNIQUEMENT de GROQ_API_KEY : jamais dans les prompts, journaux ou erreurs."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ModelError("Clé API Groq absente : définis la variable d'environnement GROQ_API_KEY "
                         "(ou saisis-la dans la barre latérale).")
    payload = {"model": model, "messages": _to_openai_messages(messages), "temperature": 0,
               "max_completion_tokens": num_predict, "response_format": {"type": "json_object"},
               "reasoning_effort": "none"}                      # coupe la « réflexion » (sinon contenu vide / <think>)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def post(body):
        try:
            return _http_post(GROQ_URL, headers, body, timeout)
        except Exception as ex:
            raise ModelError(f"Groq injoignable ({type(ex).__name__}) : vérifie ta connexion internet.") from None

    r = post(payload)
    if r.status_code == 400 and "reasoning" in (r.text or "").lower():     # modèle qui refuse reasoning_effort
        payload.pop("reasoning_effort")
        payload["reasoning_format"] = "hidden"
        r = post(payload)
    if r.status_code != 200:
        raise ModelError(_redact(explain_groq_error(r.status_code, r.text, model), key))
    try:
        return r.json()["choices"][0]["message"]["content"] or ""
    except Exception:
        raise ModelError("Réponse Groq illisible.") from None


# ---------- Appel du moteur choisi ----------
def call_vlm(question, evidence, images, model, num_ctx=4096, num_predict=900, host="http://127.0.0.1:11434",
             max_attempts=2, stats: dict | None = None):
    """Retourne le texte brut du moteur. `model` : « groq:<modèle> », le mode extractif, ou un modèle Ollama.
    Si la sortie est vide/non-JSON/tronquée, on réessaie avec un budget de tokens doublé.
    `stats["calls"]` reçoit le nombre d'appels réellement faits (pour le budget de la requête)."""
    if model == EXTRACTIVE_MODEL:
        return extractive_answer(question, evidence, photo=any(i.get("id") == PHOTO_ID for i in images))
    messages = build_messages(question, evidence, images)
    use_groq = model.startswith(GROQ_PREFIX)
    client = None
    if not use_groq:
        from ollama import Client
        client = Client(host=host, timeout=600)
    raw = ""
    for i in range(max(1, max_attempts)):
        if stats is not None:
            stats["calls"] = stats.get("calls", 0) + 1
        budget = num_predict * (2 ** i)
        if use_groq:
            raw = groq_chat(model[len(GROQ_PREFIX):], messages, budget)
        else:
            try:
                result = _chat(client, model, messages, num_ctx, budget)
            except Exception as ex:
                raise ModelError(explain_model_error(ex, model)) from ex
            raw = result.message.content or ""
        try:
            parse_json(raw)
            return raw
        except (json.JSONDecodeError, ValueError):
            continue
    return raw

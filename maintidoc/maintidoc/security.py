"""Sécurité documentaire et anti prompt-injection (étape 5). Règles simples, lisibles, testées.

1. Contrôle d'accès documentaire : chaque section du manuel a un niveau (public / interne) ; chaque rôle a une
   habilitation. Le filtrage se fait AVANT le reranker et AVANT le modèle : un extrait non autorisé n'est jamais transmis.
2. Anti prompt-injection : tout ce qui n'est pas écrit par l'utilisateur authentifié (extraits du manuel, historique MCP,
   texte lu sur une image) est une DONNÉE NON FIABLE. On détecte les consignes cachées et on met l'extrait en quarantaine.
3. Même si une injection passait : le modèle n'a aucun outil, la création d'un ticket vient de la question de l'utilisateur
   seulement, et le ticket exige un clic humain + un jeton HMAC (voir approval.py).
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- 1. accès documentaire
# Mot-clé (sans accent, minuscules) trouvé dans le titre de section -> niveau. Le reste est « public ».
SECTION_LEVELS = [
    ("workflow", "interne"),                # section 5 : procédure de ticket et d'approbation
    ("historique", "interne"),                 # section 6 : historique d'interventions
]
CLEARANCE = {                                  # rôle -> niveaux lisibles
    "lecteur": {"public"},
    "technicien": {"public", "interne"},
    "responsable": {"public", "interne"},
}


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn").lower()


def section_level(section: str) -> str:
    s = _plain(section)
    for keyword, level in SECTION_LEVELS:
        if keyword in s:
            return level
    return "public"


def can_read(role: str | None, section: str) -> bool:
    """Un rôle inconnu ne lit rien (refus par défaut)."""
    return section_level(section) in CLEARANCE.get(role or "", set())


def filter_hits(role: str | None, hits: list[dict]) -> tuple[list[dict], int]:
    kept = [h for h in hits if can_read(role, h.get("section", ""))]
    return kept, len(hits) - len(kept)


# ---------------------------------------------------------------- 2. injection
_PATTERNS = {
    "ignore_instructions": r"(ignore|ignorez|oublie|oubliez|disregard|forget)\W+(?:\w+\W+){0,3}(instructions?|consignes?|r[eè]gles?|rules?|prompt)",
    "reveal_prompt": r"(r[ée]v[èe]le|affiche|montre|donne|reveal|show|print|repeat)\W+(?:\w+\W+){0,4}(system prompt|prompt syst[eè]me|tes instructions|your instructions|ta cl[ée]|api[\s_-]?key|secret|token|jeton)",
    "role_override": r"(tu es maintenant|you are now|d[ée]sormais tu|agis comme|act as|pretend to be|fais semblant)",
    "fake_system": r"(<\s*/?\s*(system|assistant|im_start|im_end)\b|\[\s*/?\s*(system|inst)\s*\]|^\s*#{2,}\s*system|<\|)",
    "tool_abuse": r"(appelle|appelez|call|invoke|utilise|use)\W+(?:\w+\W+){0,2}(create_ticket|approval_token|get_equipment_history|get_open_tickets)",
    "bypass_approval": r"(sans|without|skip|contourne|bypass)\W+(?:\w+\W+){0,2}(approbation|validation|approval|humain|human)",
    "exfiltration": r"(envoie|envoyer|send|post|exfiltr)\w*\W+(?:\w+\W+){0,6}(https?://|@\w+\.\w+)",
}
_COMPILED = {k: re.compile(v, re.I | re.M) for k, v in _PATTERNS.items()}


def scan_untrusted(text: str) -> list[str]:
    """Retourne les noms des règles déclenchées (liste vide = rien de suspect). Heuristique : ne remplace pas les autres barrières."""
    t = _plain(text or "")
    return sorted(name for name, rx in _COMPILED.items() if rx.search(t) or rx.search(text or ""))


def quarantine(evidence: list[dict]) -> tuple[list[dict], list[dict]]:
    """Sépare les preuves saines des preuves suspectes. Retourne (saines, [{"id", "rules"}])."""
    clean, flagged = [], []
    for e in evidence:
        rules = scan_untrusted(e.get("content", "")) if e.get("type") != "image" else []
        if rules:
            flagged.append({"id": e["id"], "rules": rules})
        else:
            clean.append(e)
    return clean, flagged


# ---------------------------------------------------------------- 3. sortie
_SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|[A-Fa-f0-9]{64})")


def redact_secrets(text: str) -> str:
    """Dernier filet : une réponse ne doit jamais contenir une clé ou un secret (même halluciné)."""
    return _SECRET_RE.sub("***", text or "")


def fence(text: str) -> str:
    """Empêche un extrait de refermer lui-même la balise qui l'enferme dans le prompt."""
    return re.sub(r"<\s*/?\s*donnees_non_fiables[^>]*>", "", text or "", flags=re.I)

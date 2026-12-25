"""Approbation humaine : jeton signé lié à l'UTILISATEUR et au CONTENU EXACT du ticket.

- Le jeton n'est créé par l'application qu'au moment où la personne clique « Approuver ».
- Le serveur MCP le revérifie : toute modification du titre/description/équipement/utilisateur l'invalide.
- La clé d'idempotence dépend du contenu : un double clic ou un rejeu ne crée jamais deux tickets.
- Le secret n'est jamais envoyé au modèle ni écrit dans les prompts ou les journaux.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time

from . import config

TOKEN_TTL_SECONDS = 15 * 60


def get_secret() -> bytes:
    """Variable d'environnement MAINTIDOC_APPROVAL_SECRET, sinon fichier local généré une fois (hors Git)."""
    env = os.environ.get("MAINTIDOC_APPROVAL_SECRET")
    if env:
        return env.encode()
    path = config.DATA_DIR / ".approval_secret"
    config.DATA_DIR.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip().encode()


def canonical(user: str, equipment_id: str, title: str, description: str) -> str:
    return json.dumps({"user": user, "equipment_id": equipment_id, "title": title.strip(),
                       "description": description.strip()}, sort_keys=True, ensure_ascii=False)


def idempotency_key(user: str, equipment_id: str, title: str, description: str) -> str:
    return "idem-" + hashlib.sha256(canonical(user, equipment_id, title, description).encode()).hexdigest()[:24]


def make_token(user: str, equipment_id: str, title: str, description: str, secret: bytes | None = None,
               now: float | None = None) -> str:
    ts = str(int(now if now is not None else time.time()))
    mac = hmac.new(secret or get_secret(), f"{ts}|{canonical(user, equipment_id, title, description)}".encode(),
                   hashlib.sha256).hexdigest()
    return f"{ts}.{mac}"


def verify_token(token: str, user: str, equipment_id: str, title: str, description: str,
                 secret: bytes | None = None, ttl: int = TOKEN_TTL_SECONDS, now: float | None = None):
    """Retourne (ok, raison)."""
    try:
        ts, mac = (token or "").split(".", 1)
        issued = int(ts)
    except ValueError:
        return False, "jeton absent ou mal formé"
    expected = hmac.new(secret or get_secret(), f"{ts}|{canonical(user, equipment_id, title, description)}".encode(),
                        hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, expected):
        return False, "jeton invalide pour ce contenu ou cet utilisateur (contenu modifié ?)"
    if (now if now is not None else time.time()) - issued > ttl:
        return False, "jeton expiré : une nouvelle approbation est nécessaire"
    return True, "ok"

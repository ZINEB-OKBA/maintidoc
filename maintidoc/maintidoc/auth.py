"""Authentification (étape 5) : mot de passe haché (PBKDF2-SHA256, sel, 200 000 itérations) + verrouillage anti force brute.

Comptes FICTIFS de démonstration. Les mots de passe de démo sont dans le README (ils protègent un prototype fictif,
pas de vraies données). En usage réel : fichier utilisateurs hors Git (MAINTIDOC_USERS_FILE) ou annuaire d'entreprise (SSO).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

ITERATIONS = 200_000
MAX_FAILURES = 5
LOCK_SECONDS = 60

DEMO_HASHES = {
    "tech.amine": "cff7d48d9b969dd8$2c208be13f7ad1fcceb16fdcb874362034334a88309f344a5b4a6faea67f64f0",
    "resp.salma": "d3f50f0187ef5ee5$ddfbb756e3978f3dbbffdf413ae7454336099440ce04cc051a5ca60385ab64b4",
    "lecteur.youssef": "2ee4630dfbc10abf$1abb6a5f91d02a6eead1a465f3e9cf22ea117d4ca62119b72991088e78f6199f",
}


def hash_password(password: str, salt: str) -> str:
    return f"{salt}${hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), ITERATIONS).hex()}"


def load_hashes() -> dict[str, str]:
    path = os.environ.get("MAINTIDOC_USERS_FILE")
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(DEMO_HASHES)


class Authenticator:
    """Une instance par session : le compteur d'échecs est en mémoire (réinitialisé au redémarrage)."""

    def __init__(self, hashes: dict[str, str] | None = None, clock=time.time):
        self.hashes = hashes if hashes is not None else load_hashes()
        self.clock = clock
        self.failures: dict[str, list] = {}          # user -> [nombre, début de verrouillage]

    def locked_for(self, user: str) -> int:
        n, since = self.failures.get(user, [0, 0.0])
        if n >= MAX_FAILURES:
            left = int(since + LOCK_SECONDS - self.clock())
            if left > 0:
                return left
            self.failures.pop(user, None)
        return 0

    def check(self, user: str, password: str) -> tuple[bool, str]:
        """Retourne (ok, code) : code ∈ ok | locked | bad_credentials. Même message pour utilisateur inconnu ou mauvais mot de passe."""
        if self.locked_for(user):
            return False, "locked"
        stored = self.hashes.get(user)
        salt = stored.split("$", 1)[0] if stored else "inconnu"
        candidate = hash_password(password or "", salt)       # on calcule toujours : même durée si l'utilisateur n'existe pas
        ok = bool(stored) and hmac.compare_digest(candidate, stored)
        if ok:
            self.failures.pop(user, None)
            return True, "ok"
        n, _ = self.failures.get(user, [0, 0.0])
        self.failures[user] = [n + 1, self.clock()]
        return False, "locked" if n + 1 >= MAX_FAILURES else "bad_credentials"

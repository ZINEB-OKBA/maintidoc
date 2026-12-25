"""Journal d'audit applicatif minimal (étape 5) : QUI a fait QUOI et QUAND, jamais le contenu.

Aucune question en clair (empreinte courte + longueur seulement), aucune photo, aucun ticket, aucune clé.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config

DB_PATH = Path(os.environ.get("MAINTIDOC_AUDIT_DB", config.DATA_DIR / "app_audit.db"))
EVENTS = {"login_ok", "login_fail", "lockout", "logout", "ask", "blocked_question", "quarantine",
          "access_filtered", "approve", "reject"}


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS app_audit(ts TEXT, user TEXT, event TEXT, detail TEXT)")
    return con


def fingerprint(text: str) -> dict:
    """Empreinte non réversible en pratique pour un texte libre : suffit pour recouper, pas pour relire."""
    return {"sha": hashlib.sha256((text or "").encode()).hexdigest()[:10], "len": len(text or "")}


def log(user: str | None, event: str, **detail) -> None:
    if event not in EVENTS:
        raise ValueError(f"événement d'audit inconnu : {event}")
    con = _connect()
    try:
        con.execute("INSERT INTO app_audit VALUES (?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), user or "-", event,
                     json.dumps(detail, ensure_ascii=False, sort_keys=True)))
        con.commit()
    finally:
        con.close()


def recent(limit: int = 30) -> list[dict]:
    con = _connect()
    try:
        rows = con.execute("SELECT ts,user,event,detail FROM app_audit ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    finally:
        con.close()
    return [{"ts": r[0], "user": r[1], "event": r[2], "detail": r[3]} for r in rows]

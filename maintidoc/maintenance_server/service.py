"""Service de maintenance FICTIF : base SQLite, utilisateurs, autorisations, audit.

Toute la logique métier est ici (testable sans MCP). server.py ne fait que l'exposer en outils MCP.
Les outils RENVOIENT {"ok": False, "error": ...} au lieu de lever une exception : avec mcp 2.x,
une exception dans un outil est masquée par un message générique.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from maintidoc import approval, config

DB_PATH = Path(os.environ.get("MAINTIDOC_DB", config.DATA_DIR / "maintenance.db"))

# Utilisateurs FICTIFS : rôle + groupes d'équipements autorisés.
USERS = {
    "tech.amine":     {"role": "technicien",   "groups": ["san-lab-2000"]},
    "resp.salma":     {"role": "responsable",  "groups": ["san-lab-2000", "san-lab-1000"]},
    "lecteur.youssef": {"role": "lecteur",     "groups": ["san-lab-2000"]},
}
CAN_CREATE = {"technicien", "responsable"}

EQUIPMENT = [  # (id, nom, groupe d'accès)
    ("SAN-LAB-2000", "Baie de stockage SAN-LAB 2000", "san-lab-2000"),
    ("SAN-LAB-1000", "Baie de stockage SAN-LAB 1000 (autre famille)", "san-lab-1000"),
]

# Historique repris du manuel (section « Historique », page 7). Les statuts ouvert/clos sont AJOUTÉS pour la démo.
SEED_TICKETS = [
    ("INC-104", "SAN-LAB-2000", "2026-09-18", "Fabric A", "Perte temporaire de chemin HBA1 ; surveillance", "clos"),
    ("INC-117", "SAN-LAB-2000", "2026-10-02", "Disque B03", "Pre-alerte ; examen du groupe de protection", "ouvert"),
    ("INC-125", "SAN-LAB-2000", "2026-10-20", "Volume VOL-DB", "Capacite a 88 % ; analyse de tendance", "ouvert"),
    ("INC-130", "SAN-LAB-2000", "2026-10-25", "Controleur B", "Evenement non reproductible ; suivi", "clos"),
    ("INC-090", "SAN-LAB-1000", "2026-08-11", "Alimentation 2", "Remplacement preventif planifie", "clos"),
]


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS equipment(id TEXT PRIMARY KEY, name TEXT, grp TEXT);
        CREATE TABLE IF NOT EXISTS tickets(
            ticket_id TEXT PRIMARY KEY, equipment_id TEXT, date TEXT, asset TEXT, observation TEXT,
            status TEXT, title TEXT, created_by TEXT, idempotency_key TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS audit(ts TEXT, user TEXT, tool TEXT, equipment_id TEXT, outcome TEXT);
    """)
    if con.execute("SELECT COUNT(*) FROM equipment").fetchone()[0] == 0:
        con.executemany("INSERT INTO equipment VALUES (?,?,?)", EQUIPMENT)
        con.executemany("INSERT INTO tickets(ticket_id,equipment_id,date,asset,observation,status,created_by) "
                        "VALUES (?,?,?,?,?,?,'seed')", SEED_TICKETS)
        con.commit()
    return con


def _audit(con, user, tool, equipment_id, outcome):
    """Journalisation minimale : métadonnées uniquement (jamais le contenu du ticket)."""
    con.execute("INSERT INTO audit VALUES (?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), user, tool, equipment_id, outcome))
    con.commit()


def _deny(con, user, tool, equipment_id, code, message):
    _audit(con, user, tool, equipment_id, f"refus:{code}")
    return {"ok": False, "error": code, "message": message}


def _authorize(con, user, tool, equipment_id, need_create=False):
    """Vérifie utilisateur, rôle et groupe d'accès À CHAQUE APPEL. Retourne (None, erreur) ou (équipement, None)."""
    profile = USERS.get(user or "")
    if profile is None:
        return None, _deny(con, user, tool, equipment_id, "unauthenticated", "Utilisateur inconnu ou non authentifié.")
    eq = con.execute("SELECT * FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
    if eq is None:
        return None, _deny(con, user, tool, equipment_id, "unknown_equipment", f"Équipement inconnu : {equipment_id}.")
    if eq["grp"] not in profile["groups"]:
        return None, _deny(con, user, tool, equipment_id, "forbidden", "Accès refusé à cet équipement.")
    if need_create and profile["role"] not in CAN_CREATE:
        return None, _deny(con, user, tool, equipment_id, "forbidden", f"Le rôle « {profile['role']} » ne peut pas créer de ticket.")
    return eq, None


def _row(r):
    return {"ticket_id": r["ticket_id"], "date": r["date"], "asset": r["asset"],
            "observation": r["observation"], "status": r["status"]}


def get_equipment_history(user, equipment_id):
    con = connect()
    try:
        eq, err = _authorize(con, user, "get_equipment_history", equipment_id)
        if err:
            return err
        rows = con.execute("SELECT * FROM tickets WHERE equipment_id=? ORDER BY date, ticket_id", (equipment_id,)).fetchall()
        _audit(con, user, "get_equipment_history", equipment_id, f"ok:{len(rows)}")
        return {"ok": True, "equipment_id": equipment_id, "interventions": [_row(r) for r in rows]}
    finally:
        con.close()


def get_open_tickets(user, equipment_id):
    con = connect()
    try:
        eq, err = _authorize(con, user, "get_open_tickets", equipment_id)
        if err:
            return err
        rows = con.execute("SELECT * FROM tickets WHERE equipment_id=? AND status='ouvert' ORDER BY date, ticket_id",
                           (equipment_id,)).fetchall()
        _audit(con, user, "get_open_tickets", equipment_id, f"ok:{len(rows)}")
        return {"ok": True, "equipment_id": equipment_id, "open_tickets": [_row(r) for r in rows]}
    finally:
        con.close()


def create_ticket(user, equipment_id, title, description, approval_token):
    con = connect()
    try:
        eq, err = _authorize(con, user, "create_ticket", equipment_id, need_create=True)
        if err:
            return err
        title, description = (title or "").strip(), (description or "").strip()
        if not title or len(title) > 120 or not description or len(description) > 2000:
            return _deny(con, user, "create_ticket", equipment_id, "invalid_input",
                         "Titre (1-120 car.) et description (1-2000 car.) obligatoires.")
        ok, reason = approval.verify_token(approval_token, user, equipment_id, title, description)
        if not ok:
            return _deny(con, user, "create_ticket", equipment_id, "not_approved", reason)
        key = approval.idempotency_key(user, equipment_id, title, description)
        existing = con.execute("SELECT * FROM tickets WHERE idempotency_key=?", (key,)).fetchone()
        if existing:
            _audit(con, user, "create_ticket", equipment_id, "duplicate")
            return {"ok": True, "duplicate": True, "ticket": {**_row(existing), "title": existing["title"]}}
        n = max(int(r[0].split("-")[1]) for r in con.execute("SELECT ticket_id FROM tickets").fetchall()) + 1
        tid = f"INC-{n:03d}"
        con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
                    (tid, equipment_id, date.today().isoformat(), "(à préciser)", description, "ouvert", title, user, key))
        con.commit()
        _audit(con, user, "create_ticket", equipment_id, f"created:{tid}")
        return {"ok": True, "duplicate": False,
                "ticket": {"ticket_id": tid, "date": date.today().isoformat(), "status": "ouvert", "title": title}}
    finally:
        con.close()

from maintenance_server import service
from maintidoc import approval
from maintidoc.mcp_client import MaintenanceClient

E, T, D = "SAN-LAB-2000", "Alerte AL-01 sur fabric A", "Chemin FC degrade sur HBA1"


def create(user, **kw):
    args = dict(equipment_id=E, title=T, description=D)
    args.update(kw)
    token = kw.pop("token", None)
    return service.create_ticket(user, args["equipment_id"], args["title"], args["description"],
                                 approval.make_token(user, args["equipment_id"], T, D) if token is None else token)


def test_historique_issu_du_manuel():
    r = service.get_equipment_history("tech.amine", E)
    assert [i["ticket_id"] for i in r["interventions"]] == ["INC-104", "INC-117", "INC-125", "INC-130"]


def test_tickets_ouverts():
    r = service.get_open_tickets("tech.amine", E)
    assert [t["ticket_id"] for t in r["open_tickets"]] == ["INC-117", "INC-125"]


def test_autorisations_par_appel():
    assert service.get_equipment_history("tech.amine", "SAN-LAB-1000")["error"] == "forbidden"
    assert service.get_equipment_history("resp.salma", "SAN-LAB-1000")["ok"] is True
    assert service.get_open_tickets("pirate", E)["error"] == "unauthenticated"
    assert service.get_open_tickets(None, E)["error"] == "unauthenticated"
    assert service.get_open_tickets("tech.amine", "XYZ")["error"] == "unknown_equipment"


def test_lecteur_ne_cree_pas():
    assert create("lecteur.youssef")["error"] == "forbidden"


def test_creation_exige_un_jeton_valide():
    assert service.create_ticket("tech.amine", E, T, D, "")["error"] == "not_approved"
    assert service.create_ticket("tech.amine", E, T, D, "1.deadbeef")["error"] == "not_approved"
    assert len(service.get_open_tickets("tech.amine", E)["open_tickets"]) == 2     # rien n'a été créé


def test_jeton_invalide_si_contenu_modifie():
    tok = approval.make_token("tech.amine", E, T, D)
    assert service.create_ticket("tech.amine", E, T, D + " (modifié)", tok)["error"] == "not_approved"


def test_creation_puis_idempotence():
    r1 = create("tech.amine")
    r2 = create("tech.amine")
    assert r1["ok"] and not r1["duplicate"] and r1["ticket"]["ticket_id"] == "INC-131"
    assert r2["ok"] and r2["duplicate"] and r2["ticket"]["ticket_id"] == "INC-131"
    assert len(service.get_open_tickets("tech.amine", E)["open_tickets"]) == 3


def test_validation_des_entrees():
    tok = approval.make_token("tech.amine", E, "", D)
    assert service.create_ticket("tech.amine", E, "", D, tok)["error"] == "invalid_input"
    long_title = "x" * 121
    assert service.create_ticket("tech.amine", E, long_title, D, approval.make_token("tech.amine", E, long_title, D))["error"] == "invalid_input"


def test_audit_sans_contenu(env):
    create("tech.amine")
    import sqlite3
    rows = sqlite3.connect(env / "maintenance.db").execute("SELECT * FROM audit").fetchall()
    assert rows and all(len(r) == 5 for r in rows)
    assert not any(D in " ".join(map(str, r)) for r in rows)        # jamais le contenu du ticket


def test_serveur_mcp_reel_via_stdio():
    """Le vrai serveur MCP, lancé en sous-processus, avec identité fournie par l'environnement."""
    c = MaintenanceClient("tech.amine")
    assert [i["ticket_id"] for i in c.call("get_equipment_history", {"equipment_id": E})["interventions"]][:2] == ["INC-104", "INC-117"]
    assert c.call("get_equipment_history", {"equipment_id": "SAN-LAB-1000"})["error"] == "forbidden"
    tok = approval.make_token("tech.amine", E, T, D)
    ok = c.call("create_ticket", {"equipment_id": E, "title": T, "description": D, "approval_token": tok})
    assert ok["ok"] and ok["ticket"]["ticket_id"] == "INC-131"
    # le même jeton ne marche pas pour un autre utilisateur
    assert MaintenanceClient("resp.salma").call("create_ticket", {"equipment_id": E, "title": T, "description": D,
                                                                  "approval_token": tok})["error"] == "not_approved"


def test_client_ne_leve_pas_si_serveur_indisponible(monkeypatch):
    c = MaintenanceClient("tech.amine", timeout=5)
    monkeypatch.setattr(c, "_params", lambda: __import__("mcp").StdioServerParameters(command="commande-inexistante-xyz"))
    r = c.call("get_open_tickets", {"equipment_id": E})
    assert r["ok"] is False and r["error"] == "mcp_unavailable"

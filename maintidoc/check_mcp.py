"""Diagnostic du serveur MCP sur CE poste (lecture seule, ne crée aucun ticket) :   python check_mcp.py"""
import sys

from maintidoc.mcp_client import MaintenanceClient

c = MaintenanceClient("tech.amine", timeout=40)
tests = [("get_equipment_history", {"equipment_id": "SAN-LAB-2000"}, "ok"),
         ("get_open_tickets", {"equipment_id": "SAN-LAB-2000"}, "ok"),
         ("get_equipment_history", {"equipment_id": "SAN-LAB-1000"}, "forbidden")]   # autre famille : refus attendu
failed = False
for tool, args, expected in tests:
    r = c.call(tool, args)
    got = "ok" if r.get("ok") else r.get("error")
    good = got == expected
    failed |= not good
    print(("OK   " if good else "ECHEC"), tool, args["equipment_id"], "->", got, "" if good else r)
if failed:
    print("\nSi l'erreur est 'mcp_unavailable' : copie-moi le message complet ci-dessus (Windows : processus enfant / chemin Python).")
    sys.exit(1)
print("\nServeur MCP opérationnel : historique, tickets ouverts et contrôle d'accès fonctionnent.")

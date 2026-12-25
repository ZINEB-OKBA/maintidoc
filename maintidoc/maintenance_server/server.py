"""Serveur MCP « maintenance » (transport stdio).  Lancé par le client :  python -m maintenance_server.server

L'identité de l'utilisateur arrive par la variable d'environnement MAINTIDOC_USER, fixée par l'application
qui lance ce processus (jamais par le modèle). Chaque appel re-vérifie les droits (voir service.py).
"""
from __future__ import annotations

import os

try:                                     # mcp >= 2 : MCPServer ; mcp 1.x : FastMCP
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                      # pragma: no cover
    from mcp.server.fastmcp import FastMCP as _Server

from maintenance_server import service

mcp = _Server("maintidoc-maintenance")


def _user() -> str | None:
    return os.environ.get("MAINTIDOC_USER")


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict:
    """Historique des interventions d'un équipement (lecture seule)."""
    return service.get_equipment_history(_user(), equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Tickets ouverts d'un équipement (lecture seule)."""
    return service.get_open_tickets(_user(), equipment_id)


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    """Crée un ticket. Exige un jeton d'approbation humaine lié à l'utilisateur et au contenu exact."""
    return service.create_ticket(_user(), equipment_id, title, description, approval_token)


if __name__ == "__main__":
    mcp.run(transport="stdio")

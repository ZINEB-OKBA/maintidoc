"""Monitoring Prometheus : compteurs et durées, jamais le contenu (ni question, ni utilisateur, ni clé)."""
from __future__ import annotations

import os

from prometheus_client import Counter, Histogram, start_http_server

REQUESTS = Counter("maintidoc_requests_total", "Demandes traitées", ["channel", "status"])
DURATION = Histogram("maintidoc_processing_seconds", "Temps de calcul hors attente humaine", ["channel"],
                     buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
LLM_CALLS = Counter("maintidoc_llm_calls_total", "Appels au modèle", ["channel"])
MCP_CALLS = Counter("maintidoc_mcp_calls_total", "Appels aux outils MCP", ["channel"])
DECISIONS = Counter("maintidoc_ticket_decisions_total", "Décisions humaines sur les brouillons", ["channel", "action", "status"])

_started: set[int] = set()


def channel() -> str:
    return os.environ.get("MAINTIDOC_CHANNEL", "web")


def record_ask(view: dict) -> None:
    c = channel()
    REQUESTS.labels(c, view.get("status") or "unknown").inc()
    DURATION.labels(c).observe(view.get("auto_seconds") or 0.0)
    LLM_CALLS.labels(c).inc(view.get("llm_calls") or 0)
    MCP_CALLS.labels(c).inc(view.get("mcp_calls") or 0)


def record_decision(action: str, view: dict, mcp_before: int = 0) -> None:
    c = channel()
    DECISIONS.labels(c, action, view.get("status") or "unknown").inc()
    MCP_CALLS.labels(c).inc(max(0, (view.get("mcp_calls") or 0) - mcp_before))


def start_server(default_port: int = 9100) -> int | None:
    """Expose /metrics. MAINTIDOC_METRICS_PORT=0 désactive. Écoute en local sauf MAINTIDOC_METRICS_ADDR."""
    port = int(os.environ.get("MAINTIDOC_METRICS_PORT", default_port))
    if not port:
        return None
    if port not in _started:
        try:
            start_http_server(port, addr=os.environ.get("MAINTIDOC_METRICS_ADDR", "127.0.0.1"))
        except OSError:
            return None              # port occupé : l'application continue sans métriques
        _started.add(port)
    return port

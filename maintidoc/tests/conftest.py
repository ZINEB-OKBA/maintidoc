import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """Base SQLite et secret d'approbation isolés pour chaque test (le sous-processus MCP les hérite)."""
    monkeypatch.setenv("MAINTIDOC_DB", str(tmp_path / "maintenance.db"))
    monkeypatch.setenv("MAINTIDOC_APPROVAL_SECRET", "secret-de-test")
    monkeypatch.setenv("MAINTIDOC_AUTH", "off")                       # les tests historiques choisissent l'utilisateur directement
    monkeypatch.setenv("MAINTIDOC_AUDIT_DB", str(tmp_path / "app_audit.db"))
    from maintidoc import audit
    monkeypatch.setattr(audit, "DB_PATH", tmp_path / "app_audit.db")
    from maintenance_server import service
    monkeypatch.setattr(service, "DB_PATH", tmp_path / "maintenance.db")
    return tmp_path

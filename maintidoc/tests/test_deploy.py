"""Étape 7 : cohérence statique du déploiement (Docker n'est pas lancé par les tests)."""
import ast
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
SVC = COMPOSE["services"]["maintidoc"]


def test_compose_ne_contient_aucun_secret_et_n_expose_que_la_machine_locale():
    text = (ROOT / "docker-compose.yml").read_text()
    assert not re.search(r"gsk_|SECRET\s*[:=]\s*\S{8,}", text)
    assert SVC["ports"] == ["127.0.0.1:8501:8501"]
    assert SVC["env_file"][0]["required"] is False                # sans .env : mode extractif, pas d'échec au démarrage
    assert SVC["environment"]["MAINTIDOC_AUTH"] == "on"           # l'authentification est active en conteneur
    assert "no-new-privileges:true" in SVC["security_opt"] and SVC["cap_drop"] == ["ALL"]
    assert "./data:/app/data" in SVC["volumes"]                   # l'index et les tickets survivent aux redémarrages


def test_dockerfile_non_root_healthcheck_et_pas_de_cle():
    d = (ROOT / "Dockerfile").read_text()
    assert "USER maintidoc" in d and "HEALTHCHECK" in d and "download.pytorch.org/whl/cpu" in d
    assert "GROQ_API_KEY" not in d and "COPY .env" not in d
    assert "--server.address=0.0.0.0" in d                        # nécessaire DANS le conteneur ; la restriction est sur le port publié


def test_env_et_donnees_ne_sont_ni_versionnes_ni_dans_l_image():
    for name in (".gitignore", ".dockerignore"):
        lines = (ROOT / name).read_text().split()
        assert ".env" in lines and "data" in " ".join(lines), name
    ex = dict(l.split("=", 1) for l in (ROOT / ".env.example").read_text().splitlines() if "=" in l and not l.startswith("#"))
    assert ex["GROQ_API_KEY"] == "" and ex["MAINTIDOC_APPROVAL_SECRET"] == ""        # modèle vide : aucune valeur réelle
    assert not (ROOT / ".env").exists()


ALIASES = {"PIL": "pillow", "yaml": "pyyaml", "fitz": "pymupdf", "pymupdf": "pymupdf", "sentence_transformers": "sentence-transformers",
           "qdrant_client": "qdrant-client", "langchain_core": "langchain-core", "huggingface_hub": "huggingface_hub"}


def test_toute_dependance_importee_est_dans_requirements():
    reqs = {re.split(r"[<>=\[]", l.strip().lower())[0].replace("_", "-") for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip()}
    local = {p.name for p in ROOT.iterdir() if p.is_dir()} | {p.stem for p in ROOT.glob("*.py")}
    missing = set()
    for f in [*ROOT.glob("*.py"), *(ROOT / "maintidoc").glob("*.py"), *(ROOT / "maintenance_server").glob("*.py")]:
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            for n in names:
                if n in sys.stdlib_module_names or n in local or n == "__future__":
                    continue
                if ALIASES.get(n, n).lower().replace("_", "-") not in reqs:
                    missing.add((f.name, n))
    assert not missing, missing

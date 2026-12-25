"""Configuration centrale : un seul endroit pour changer modèles et chemins."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
QDRANT_PATH = DATA_DIR / "qdrant"          # mode local : aucun serveur, aucun Docker
IMAGES_DIR = DATA_DIR / "images"           # fichiers images (le payload Qdrant ne garde que le chemin)
DEFAULT_PDF = ROOT / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
DOCUMENT_ID = "SAN-MAN-001"
RERANK_THRESHOLD_FILE = DATA_DIR / "rerank_threshold.json"      # écrit par `eval_run.py --calibrate --apply`

# Embeddings texte : léger (~470 Mo), multilingue. Remplaçable par BAAI/bge-m3 si la RAM le permet.
TEXT_MODEL = "intfloat/multilingual-e5-small"
TEXT_DIM = 384
# Embeddings image : CLIP (anglais surtout)
IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"
IMAGE_DIM = 512

# Rerankers multilingues (cross-encoders). Le 1er est léger ; le 2e est plus précis mais ~4x plus lourd.
RERANKERS = {
    "léger (mMiniLM, ~470 Mo)": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "précis (bge-reranker-v2-m3, ~2,2 Go)": "BAAI/bge-reranker-v2-m3",
}
DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Deux collections séparées : index textuel / index visuel
COL_TEXT = "maintidoc_text"
COL_IMAGE = "maintidoc_image"

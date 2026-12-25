"""Stockage vectoriel Qdrant : 2 collections (texte / image), métadonnées + persistance + mise à jour."""
from __future__ import annotations

import atexit
import io
import uuid

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient, models

from . import config

_NS = uuid.UUID("6f1d2c9e-0b7a-4c55-9d1e-3a8f5b2c7e10")


def get_client(path=None) -> QdrantClient:
    """Mode local (fichiers). Pour un serveur Docker : QdrantClient(url='http://localhost:6333')."""
    config.DATA_DIR.mkdir(exist_ok=True)
    client = QdrantClient(path=str(path or config.QDRANT_PATH))

    def _close():                      # fermeture propre avant l'arrêt de Python : évite le warning « __del__ »
        try:
            client.close()
        except Exception:
            pass
    atexit.register(_close)
    return client


# ---------- Modèles d'embedding (chargés à la demande, une seule fois) ----------
_text_model = _clip = None


def embed_texts(texts: list[str], kind: str = "passage") -> np.ndarray:
    """E5 exige un préfixe : 'passage: ' pour les documents, 'query: ' pour les questions."""
    global _text_model
    if _text_model is None:
        from sentence_transformers import SentenceTransformer
        _text_model = SentenceTransformer(config.TEXT_MODEL, device="cpu")
    return np.asarray(_text_model.encode([f"{kind}: {t}" for t in texts],
                                         normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def _get_clip():
    global _clip
    if _clip is None:
        from sentence_transformers import SentenceTransformer
        _clip = SentenceTransformer(config.IMAGE_MODEL, device="cpu")
    return _clip


def embed_images(png_list: list[bytes]) -> np.ndarray:
    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_list]
    return np.asarray(_get_clip().encode(ims, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def embed_image_query(query: str) -> np.ndarray:
    return np.asarray(_get_clip().encode([query], normalize_embeddings=True), dtype=np.float32)


# ---------- Collections ----------
def ensure_collections(client: QdrantClient):
    for name, dim in ((config.COL_TEXT, config.TEXT_DIM), (config.COL_IMAGE, config.IMAGE_DIM)):
        if not client.collection_exists(name):
            client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))


def point_id(record: dict) -> str:
    """Id déterministe (document + version + élément) : réindexer = écraser, jamais dupliquer."""
    return str(uuid.uuid5(_NS, f"{record['document_id']}|{record['doc_version']}|{record['id']}"))


def is_indexed(client: QdrantClient, doc_version: str) -> bool:
    if not client.collection_exists(config.COL_TEXT):
        return False
    flt = models.Filter(must=[models.FieldCondition(key="doc_version", match=models.MatchValue(value=doc_version))])
    return client.count(config.COL_TEXT, count_filter=flt, exact=True).count > 0


def delete_old_versions(client: QdrantClient, document_id: str, keep_version: str):
    """Mise à jour : quand le PDF change, on retire les points des anciennes versions."""
    flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
                        must_not=[models.FieldCondition(key="doc_version", match=models.MatchValue(value=keep_version))])
    for col in (config.COL_TEXT, config.COL_IMAGE):
        if client.collection_exists(col):
            client.delete(col, points_selector=models.FilterSelector(filter=flt))


def _payload(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("bytes",)}


def index_records(client: QdrantClient, texts, tables, images, force: bool = False) -> dict:
    ensure_collections(client)
    all_text = [*texts, *tables]
    if not all_text:
        return {"text": 0, "image": 0, "skipped": False}
    version, doc_id = all_text[0]["doc_version"], all_text[0]["document_id"]
    if not force and is_indexed(client, version):
        return {"text": 0, "image": 0, "skipped": True}   # déjà indexé : pas de recalcul
    delete_old_versions(client, doc_id, version)
    vecs = embed_texts([r["text"] for r in all_text], "passage")
    client.upsert(config.COL_TEXT, points=[models.PointStruct(id=point_id(r), vector=v.tolist(), payload=_payload(r))
                                           for r, v in zip(all_text, vecs)])
    n_img = 0
    if images:
        img_dir = config.IMAGES_DIR / version
        img_dir.mkdir(parents=True, exist_ok=True)
        for r in images:   # les fichiers vivent sur disque ; Qdrant ne garde que le chemin
            path = img_dir / f"{r['id']}.png"
            path.write_bytes(r["bytes"])
            r["image_path"] = str(path)
        ivecs = embed_images([r["bytes"] for r in images])
        client.upsert(config.COL_IMAGE, points=[models.PointStruct(id=point_id(r), vector=v.tolist(), payload=_payload(r))
                                                for r, v in zip(images, ivecs)])
        n_img = len(images)
    return {"text": len(all_text), "image": n_img, "skipped": False}


# ---------- Recherche ----------
def _hits(res, kind):
    return [{"id": h.payload["id"], "page": int(h.payload["page"]), "rank": i, "score": float(h.score),
             "type": h.payload.get("type", kind), "document_id": h.payload.get("document_id"),
             "doc_version": h.payload.get("doc_version"), "text": h.payload.get("text"),
             "figure_id": h.payload.get("figure_id"), "section": h.payload.get("section"),
             "image_path": h.payload.get("image_path"), "fields": h.payload.get("fields")}
            for i, h in enumerate(res.points, 1)]


def search_text(client, query: str, top_k: int = 8):
    q = embed_texts([query], "query")[0]
    return _hits(client.query_points(config.COL_TEXT, query=q.tolist(), limit=top_k, with_payload=True), "texte")


def _only_figures(hits: list[dict], top_k: int) -> list[dict]:
    """Garde les FIGURES du manuel (figure_id renseigné) : exclut la photo de couverture et les illustrations."""
    kept = [h for h in hits if h.get("figure_id")][:top_k]
    return [{**h, "rank": i} for i, h in enumerate(kept, 1)]


def _image_query(client, vec, top_k: int, only_figures: bool) -> list[dict]:
    res = client.query_points(config.COL_IMAGE, query=vec.tolist(), limit=top_k + (4 if only_figures else 0),
                              with_payload=True)
    hits = _hits(res, "image")
    return _only_figures(hits, top_k) if only_figures else hits


def search_image(client, query: str, top_k: int = 6, only_figures: bool = True):
    """Recherche visuelle par TEXTE (CLIP)."""
    if not client.collection_exists(config.COL_IMAGE):
        return []
    return _image_query(client, embed_image_query(query)[0], top_k, only_figures)


def search_image_by_bytes(client, image_bytes: bytes, top_k: int = 6, only_figures: bool = True):
    """Recherche visuelle par PHOTO : figures du manuel les plus proches (similarité CLIP ≠ identification)."""
    if not client.collection_exists(config.COL_IMAGE):
        return []
    return _image_query(client, embed_images([image_bytes])[0], top_k, only_figures)


def scroll_all(client, collection: str) -> list[dict]:
    """Lit tout le contenu d'une collection (utile pour l'évaluation : petit corpus)."""
    out, offset = [], None
    while True:
        pts, offset = client.scroll(collection, limit=256, offset=offset, with_payload=True)
        out += [p.payload for p in pts]
        if offset is None:
            return out

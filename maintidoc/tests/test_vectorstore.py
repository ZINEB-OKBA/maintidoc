"""La recherche visuelle ne doit renvoyer que des FIGURES (pas la couverture) ; la photo sert de requête."""
import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from maintidoc import config, vectorstore as vs


def vec(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=config.IMAGE_DIM).astype("float32")
    return v / np.linalg.norm(v)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "img")
    by_bytes = {}

    def embed_images(blist):
        return np.stack([by_bytes.setdefault(b, vec(int(hashlib.md5(b).hexdigest()[:6], 16))) for b in blist])
    monkeypatch.setattr(vs, "embed_images", embed_images)
    monkeypatch.setattr(vs, "embed_texts", lambda ts, kind="passage": np.ones((len(ts), config.TEXT_DIM), dtype="float32"))
    c = vs.get_client(tmp_path / "q")
    recs = []
    for i, (iid, page, fig) in enumerate([("P01-IMG01", 1, None), ("P02-IMG01", 2, "FIG-01"), ("P05-IMG01", 5, "FIG-04")]):
        b = io.BytesIO(); Image.new("RGB", (200, 150), (i * 80, 50, 50)).save(b, "PNG")
        recs.append({"document_id": "D", "doc_version": "v1", "page": page, "id": iid, "type": "image", "section": "",
                     "bytes": b.getvalue(), "width": 200, "height": 150, "figure_id": fig})
    txt = [{"document_id": "D", "doc_version": "v1", "page": 5, "id": "P05-TEXT", "type": "texte", "text": "x", "section": ""}]
    vs.index_records(c, txt, [], recs)
    yield c, recs, by_bytes
    c.close()


def test_recherche_texte_exclut_la_couverture(store, monkeypatch):
    c, recs, by_bytes = store
    cover = by_bytes[recs[0]["bytes"]]                       # requête = exactement le vecteur de la couverture
    monkeypatch.setattr(vs, "embed_image_query", lambda q: cover.reshape(1, -1))
    hits = vs.search_image(c, "orange LED", top_k=6)
    assert "P01-IMG01" not in [h["id"] for h in hits] and [h["rank"] for h in hits] == [1, 2]
    assert "P01-IMG01" in [h["id"] for h in vs.search_image(c, "orange LED", top_k=6, only_figures=False)]


def test_recherche_par_photo_trouve_la_figure_identique(store):
    c, recs, _ = store
    hits = vs.search_image_by_bytes(c, recs[2]["bytes"], top_k=3)                 # la « photo » = FIG-04 exactement
    assert hits[0]["id"] == "P05-IMG01" and hits[0]["figure_id"] == "FIG-04" and hits[0]["score"] > 0.99
    assert all(h["figure_id"] for h in hits) and hits[0]["image_path"].endswith(".png")

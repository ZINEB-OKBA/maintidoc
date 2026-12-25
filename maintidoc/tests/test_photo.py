import io

import pytest
from PIL import Image

from maintidoc import photo


def img_bytes(fmt="PNG", size=(640, 480), mode="RGB", color=(200, 100, 0), **save):
    b = io.BytesIO()
    Image.new(mode, size, color).save(b, fmt, **save)
    return b.getvalue()


def test_photo_valide_devient_un_jpeg_leger():
    out = photo.prepare_photo(img_bytes(size=(3000, 2000)))
    im = Image.open(io.BytesIO(out))
    assert im.format == "JPEG" and max(im.size) <= 1024 and len(out) < 300_000


def test_exif_et_gps_supprimes():
    exif = Image.Exif()
    exif[0x010F] = "FabricantSecret"
    exif[0x8825] = {1: "N", 2: (33.0, 35.0, 0.0), 3: "W", 4: (7.0, 35.0, 0.0)}      # position GPS
    raw = img_bytes("JPEG", exif=exif)
    assert b"FabricantSecret" in raw                                                   # le fichier d'origine contenait des métadonnées
    out = photo.prepare_photo(raw)
    assert b"FabricantSecret" not in out and not Image.open(io.BytesIO(out)).getexif()


def test_transparence_aplatie_sur_blanc():
    out = photo.prepare_photo(img_bytes("PNG", mode="RGBA", color=(0, 0, 0, 0)))
    r, g, b = Image.open(io.BytesIO(out)).getpixel((10, 10))
    assert min(r, g, b) > 240                                                          # pas d'image noire


@pytest.mark.parametrize("data,fragment", [
    (b"", "vide"),
    (b"ceci n'est pas une image", "illisible"),
    (b"%PDF-1.4 faux pdf", "illisible"),
    (b"x" * (photo.MAX_UPLOAD_BYTES + 1), "trop lourde"),
])
def test_photos_refusees(data, fragment):
    with pytest.raises(ValueError, match=fragment):
        photo.prepare_photo(data)


def test_format_non_accepte():
    with pytest.raises(ValueError, match="non accepté"):
        photo.prepare_photo(img_bytes("GIF"))


def test_trop_de_megapixels(monkeypatch):
    monkeypatch.setattr(photo, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="trop grande"):
        photo.prepare_photo(img_bytes(size=(50, 50)))

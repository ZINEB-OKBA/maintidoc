"""Photo fournie par l'utilisateur (upload ou caméra) : validation et nettoyage AVANT tout usage.

- formats JPEG / PNG / WebP uniquement, 8 Mo maximum, 40 mégapixels maximum (anti « bombe de décompression ») ;
- rotation EXIF appliquée puis ré-encodage en JPEG : les métadonnées (EXIF, dont la position GPS) sont supprimées ;
- redimensionnée à 1024 px max : payload léger pour le modèle ;
- gardée en mémoire seulement : jamais écrite sur disque, jamais indexée.
"""
from __future__ import annotations

import io

from PIL import Image, ImageOps

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def to_jpeg(data: bytes | Image.Image, max_side: int = 1024, quality: int = 85) -> bytes:
    """Ré-encode en JPEG RGB (transparence aplatie sur fond blanc, métadonnées supprimées)."""
    im = Image.open(io.BytesIO(data)) if isinstance(data, (bytes, bytearray)) else data
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=quality, optimize=True)   # pas de paramètre exif : rien n'est conservé
    return out.getvalue()


def prepare_photo(data: bytes) -> bytes:
    """Retourne un JPEG propre ou lève ValueError avec un message en français."""
    if not data:
        raise ValueError("Photo vide.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Photo trop lourde (8 Mo maximum).")
    try:
        im = Image.open(io.BytesIO(data))
        fmt, (w, h) = im.format, im.size
    except Exception:
        raise ValueError("Fichier illisible : ce n'est pas une image valide (JPEG, PNG ou WebP).") from None
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Format « {fmt} » non accepté : utilisez JPEG, PNG ou WebP.")
    if w * h > MAX_PIXELS:
        raise ValueError("Image trop grande (40 mégapixels maximum).")
    try:
        im.load()
        im = ImageOps.exif_transpose(im)
    except Exception:
        raise ValueError("Image corrompue : impossible de la lire entièrement.") from None
    return to_jpeg(im)

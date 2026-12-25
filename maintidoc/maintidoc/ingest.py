"""Extraction du PDF -> enregistrements (texte, tableaux, lignes de tableau, images) avec provenance.

Changements de l'étape 2 :
- cellules de tableau extraites par zone (plus de mots collés, codes AL-01 intacts) ;
- tableaux indexés LIGNE PAR LIGNE (recommandation du manuel, page 9) + tableau entier ;
- chaque élément porte le titre de sa section (aide l'embedding et le reranker) ;
- le jeu de test intégré au manuel (section 7) est retiré de l'index pour éviter la fuite d'évaluation.
"""
from __future__ import annotations

import hashlib
import io
import re

import pymupdf
from PIL import Image

from .config import DOCUMENT_ID

# Si la logique d'extraction change, on incrémente : le hash change, donc l'index est reconstruit.
PARSER_VERSION = "p2"
# Section du manuel qui contient les questions de test + sources attendues (ne doit pas être indexée).
EVAL_SECTION_MARKER = "Jeu de questions"
FOOTER_RE = re.compile(r"^\s*SAN-MAN-001\s*\|.*?Page\s+\d+\s*$", re.M)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_rgb(im: Image.Image) -> Image.Image:
    """Évite les images noires : on aplatit la transparence sur fond blanc."""
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _cell_text(page, bbox) -> str:
    return _norm(page.get_text("text", clip=pymupdf.Rect(bbox)))


def _clean_page_text(text: str) -> str:
    text = FOOTER_RE.sub("", text)
    i = text.find(EVAL_SECTION_MARKER)
    if i != -1:
        text = text[:text.rfind("\n", 0, i) if text.rfind("\n", 0, i) != -1 else i]
        # on coupe depuis le titre "7. Jeu de questions..." jusqu'à la fin de la page
        text = re.sub(r"\n?\s*7\.\s*$", "", text.rstrip())
    return text.strip()


def _is_eval_table(header: list[str]) -> bool:
    h = " ".join(header).lower()
    return "question" in h and "source attendue" in h


def check_pdf(data: bytes) -> list[str]:
    """Détecte un PDF abîmé : toute page sans texte extractible est signalée (corruption zlib/polices, ou scan à OCRiser)."""
    problems = []
    doc = pymupdf.open(stream=data, filetype="pdf")
    for i, page in enumerate(doc, 1):
        if len(page.get_text("text").strip()) == 0:
            problems.append(f"page {i} : aucun texte extractible")
    doc.close()
    return problems


def parse_pdf(data: bytes, document_id: str = DOCUMENT_ID):
    """Retourne (texts, tables, images). `tables` contient les tableaux entiers ET leurs lignes."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    digest = sha256(data + PARSER_VERSION.encode())[:12]
    texts, tables, images = [], [], []
    for page_index, page in enumerate(doc):
        p = page_index + 1
        base = {"document_id": document_id, "doc_version": digest, "page": p}
        raw = page.get_text("text", sort=True)
        text = _clean_page_text(raw)
        section = _norm(text.split("\n", 1)[0]) if text else ""
        if len(text) >= 60:  # ignore les pages quasi vides (ex. page 8 : pied de page seul)
            texts.append({**base, "id": f"P{p:02d}-TEXT", "type": "texte", "section": section, "text": text})
        try:
            for j, table in enumerate(page.find_tables().tables, 1):
                rows = [[_cell_text(page, c) if c else "" for c in r.cells] for r in table.rows]
                rows = [r for r in rows if any(r)]
                if len(rows) < 2 or _is_eval_table(rows[0]):
                    continue
                header, body = rows[0], rows[1:]
                tid = f"P{p:02d}-TAB{j:02d}"
                lines = [" | ".join(f"{h}: {v}" for h, v in zip(header, r) if v) for r in body]
                tables.append({**base, "id": tid, "type": "tableau", "section": section,
                               "text": f"[{section}] " + "\n".join(lines), "header": header, "rows": body})
                for k, (r, line) in enumerate(zip(body, lines), 1):
                    tables.append({**base, "id": f"{tid}-R{k:02d}", "type": "ligne_tableau", "table_id": tid,
                                   "row": k, "section": section, "text": f"[{section}] {line}",
                                   "fields": dict(zip(header, r))})
        except Exception:
            pass  # certains PDF ne se prêtent pas au détecteur de tableaux
        figs = re.findall(r"FIG-\d{2}", text)  # figure_id lu dans le texte de la page (légende en premier)
        seen = set()
        for j, info in enumerate(page.get_images(full=True), 1):
            xref = info[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                im = _to_rgb(Image.open(io.BytesIO(doc.extract_image(xref)["image"])))
                if im.width < 120 or im.height < 85:
                    continue
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                images.append({**base, "id": f"P{p:02d}-IMG{j:02d}", "type": "image", "section": section,
                               "bytes": buf.getvalue(), "width": im.width, "height": im.height,
                               "figure_id": figs[0] if figs else None})
            except Exception:
                continue
    doc.close()
    return texts, tables, images

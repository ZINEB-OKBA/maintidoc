"""Recherche hybride : texte (+ reranker) et image, fusion RRF par page, sélection fine des preuves."""
from __future__ import annotations

from pathlib import Path

from . import security, vectorstore


def fuse_rrf(text_hits, visual_hits, k: int = 60):
    """Reciprocal Rank Fusion au niveau des pages : on fusionne des RANGS, pas des scores."""
    totals, contributors = {}, {}
    for source, hits in (("texte", text_hits), ("visuel", visual_hits)):
        seen = set()
        for h in hits:
            if h["page"] in seen:      # seul le meilleur rang de chaque page compte
                continue
            seen.add(h["page"])
            totals[h["page"]] = totals.get(h["page"], 0) + 1.0 / (k + h["rank"])
            contributors.setdefault(h["page"], []).append(source)
    return [{"page": p, "rrf": s, "sources": sorted(set(contributors[p]))}
            for p, s in sorted(totals.items(), key=lambda x: -x[1])]


def select_evidence(text_hits, visual_hits, pages, max_elements=4, max_images=1, max_chars=6000):
    """Preuves = les meilleurs ÉLÉMENTS (ligne de tableau, paragraphe...) des pages retenues, pas la page entière."""
    keep = {p["page"] for p in pages}
    evidence, used = [], 0
    for h in text_hits:
        if h["page"] not in keep or len(evidence) >= max_elements or used >= max_chars:
            continue
        content = h["text"][: min(2500, max_chars - used)]
        evidence.append({"id": h["id"], "page": h["page"], "type": h["type"], "content": content})
        used += len(content)
    images = []
    for h in visual_hits:
        if h["page"] in keep and len(images) < max_images and h.get("image_path") and Path(h["image_path"]).is_file():
            images.append({"id": h["id"], "page": h["page"], "figure_id": h.get("figure_id"),
                           "bytes": Path(h["image_path"]).read_bytes()})
            evidence.append({"id": h["id"], "page": h["page"], "type": "image",
                             "content": f"Image originale ({h.get('figure_id') or 'sans figure_id'})."})
    return evidence, images


UNRESTRICTED = object()        # réservé aux outils hors application (évaluation) : l'application passe TOUJOURS un rôle


def retrieve(client, question: str, visual_query: str = "", reranker=None, top_text: int = 10,
             top_pages: int = 3, max_elements: int = 4, max_images: int = 1, query_image: bytes | None = None,
             role=UNRESTRICTED):
    """Retourne tout ce qu'il faut pour l'affichage ET pour la génération (y compris l'avant/après reranker).
    `role` : filtre d'accès documentaire appliqué AVANT le reranker et le modèle (None = rôle inconnu = rien de lisible)."""
    restricted = role is not UNRESTRICTED
    dense = vectorstore.search_text(client, question, top_k=top_text * 2 if restricted else top_text)
    denied = 0
    if restricted:
        dense, denied = security.filter_hits(role, dense)
        dense = dense[:top_text]
    reranked = reranker.rerank(question, dense) if reranker else dense
    if query_image:                      # photo de l'utilisateur : elle remplace la requête visuelle textuelle
        visual = vectorstore.search_image_by_bytes(client, query_image, top_k=6)
    else:
        visual = vectorstore.search_image(client, visual_query, top_k=6) if visual_query.strip() else []
    if restricted:
        visual, d2 = security.filter_hits(role, visual)
        denied += d2
    pages = fuse_rrf(reranked, visual)[:top_pages]
    evidence, images = select_evidence(reranked, visual, pages, max_elements, max_images)
    return {"dense": dense, "reranked": reranked if reranker else None, "visual": visual,
            "pages": pages, "evidence": evidence, "images": images, "access_filtered": denied}

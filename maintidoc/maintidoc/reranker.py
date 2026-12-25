"""Reranker multilingue (cross-encoder) : relit chaque paire (question, passage) et reclasse les candidats."""
from __future__ import annotations

from . import config


class Reranker:
    def __init__(self, model_name: str = config.DEFAULT_RERANKER):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=512, device="cpu")

    def rerank(self, query: str, hits: list[dict]) -> list[dict]:
        if not hits:
            return []
        scores = self.model.predict([(query, h["text"]) for h in hits], show_progress_bar=False)
        ranked = sorted(zip(hits, scores), key=lambda x: -float(x[1]))
        return [{**h, "dense_rank": h["rank"], "rank": i, "rerank_score": float(s)}
                for i, (h, s) in enumerate(ranked, 1)]

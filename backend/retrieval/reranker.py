"""Cross-encoder re-ranking of retrieval candidates."""

from typing import Any, Dict, List, Protocol

from backend.retrieval.config import RERANKER_MODEL


class Reranker(Protocol):
    """Anything that re-orders candidates for a query."""

    def rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_n: int
    ) -> List[Dict[str, Any]]:
        """Returns the best top_n candidates, best first, with 'score' set."""
        ...


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = RERANKER_MODEL, device: str = "auto"):
        import torch
        from sentence_transformers import CrossEncoder

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_n: int
    ) -> List[Dict[str, Any]]:
        """Scores each candidate's embed_text (or content) against the query."""
        if not candidates:
            return []
        pairs = [(query, c.get("embed_text") or c.get("content", "")) for c in candidates]
        scores = self.model.predict(pairs, batch_size=32)
        scored = [dict(c, score=float(s)) for c, s in zip(candidates, scores)]
        scored.sort(key=lambda c: -c["score"])
        return scored[:top_n]

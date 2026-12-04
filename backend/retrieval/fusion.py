"""Reciprocal rank fusion of several ranked id lists."""

from typing import Dict, List


def rrf_fuse(rankings: List[List[str]], k: int = 60) -> List[str]:
    """Fuses rankings: score(id) = sum of 1 / (k + rank); best first, ties by first seen."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])

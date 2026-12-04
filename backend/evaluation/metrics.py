"""Scoring functions for retrieval and refusal behaviour."""

import re
from typing import List

from backend.evaluation.dataset import EvalQuestion
from backend.generation.config import FALLBACK_SENTENCE


def search_hit(q: EvalQuestion, retrieved_chapters: List[int]) -> bool:
    """True when any retrieved passage comes from an expected chapter."""
    return bool(set(q.expected_chapters) & set(retrieved_chapters))


def coverage(q: EvalQuestion, retrieved_chapters: List[int]) -> float:
    """Share of arcs (or expected chapters, without arcs) hit by the retrieved passages."""
    got = set(retrieved_chapters)
    groups = list(q.arcs.values()) if q.arcs else [[c] for c in q.expected_chapters]
    if not groups:
        return 0.0
    return sum(1 for g in groups if got & set(g)) / len(groups)


_LIMITED_REFUSAL = re.compile(r"^i couldn['\u2019]t find this in chapters 1[\u2013-]\d+$")


def is_refusal(answer: str) -> bool:
    """True for the exact fallback sentence or its chapter-limited form (case, spacing, '.')."""
    text = answer.strip().rstrip(".").strip().lower()
    return text == FALLBACK_SENTENCE.lower() or bool(_LIMITED_REFUSAL.match(text))


def refusal_correct(q: EvalQuestion, answer: str) -> bool:
    """True when the model refused exactly when the question is not in the book."""
    return is_refusal(answer) == (q.category == "not_in_book")

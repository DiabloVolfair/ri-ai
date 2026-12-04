"""Checks on the evaluation question set in data/eval/questions.json."""

from collections import Counter
from pathlib import Path

import pytest

from backend.evaluation.dataset import CATEGORIES, load_questions

QUESTIONS = str(Path(__file__).resolve().parent.parent / "data" / "eval" / "questions.json")


def test_questions_file_is_valid_and_balanced():
    qs = load_questions(QUESTIONS)
    assert 25 <= len(qs) <= 40
    counts = Counter(q.category for q in qs)
    assert all(counts[c] >= 4 for c in CATEGORIES)
    assert all(q.arcs for q in qs if q.category == "broad")
    assert len({q.id for q in qs}) == len(qs)


@pytest.mark.owner_gate
def test_owner_review_complete():
    """Passes only once the owner has filled every answer and chapter list."""
    for q in load_questions(QUESTIONS):
        if q.pending_full_book:
            continue
        assert "TODO-owner" not in q.reference_answer, q.id
        if q.category != "not_in_book":
            assert q.expected_chapters, q.id
        for arc, chapters in (q.arcs or {}).items():
            assert chapters, f"{q.id}: arc '{arc}' is empty"

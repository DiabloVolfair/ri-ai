"""Tests for evaluation dataset loading and scoring metrics."""

import json

import pytest

from backend.evaluation.dataset import EvalQuestion, load_questions
from backend.evaluation.metrics import coverage, refusal_correct, search_hit


def make_q(**kw) -> EvalQuestion:
    defaults = dict(
        id="q1",
        question="Who?",
        category="character",
        reference_answer="ref",
        expected_chapters=[1],
        arcs=None,
        pending_full_book=False,
    )
    defaults.update(kw)
    return EvalQuestion(**defaults)


def test_search_hit_true_when_any_expected_chapter_retrieved():
    q = make_q(expected_chapters=[12, 40])
    assert search_hit(q, [3, 40, 99]) is True
    assert search_hit(q, [3, 99]) is False


def test_coverage_uses_arcs_when_present():
    q = make_q(
        category="broad",
        expected_chapters=[5, 300, 900],
        arcs={"early": [5], "mid": [300], "late": [900]},
    )
    assert coverage(q, [5, 300]) == pytest.approx(2 / 3)


def test_coverage_falls_back_to_chapters():
    assert coverage(make_q(expected_chapters=[1, 2]), [2]) == 0.5


def test_refusal_correct_for_not_in_book():
    q = make_q(category="not_in_book")
    assert refusal_correct(q, "I could not find this in the book")
    assert not refusal_correct(q, "Fang Yuan did it [RI-0001-001]")


def test_refusal_correct_for_answerable():
    q = make_q(category="character")
    assert refusal_correct(q, "He is ... [RI-0001-001]")
    assert not refusal_correct(q, "  i could not find this in the book.  ")


def test_load_questions_rejects_unknown_category(tmp_path):
    p = tmp_path / "q.json"
    p.write_text(json.dumps([{
        "id": "q1", "question": "x", "category": "bogus",
        "reference_answer": "", "expected_chapters": [],
    }]))
    with pytest.raises(ValueError, match="q1"):
        load_questions(str(p))


def test_load_questions_rejects_missing_field(tmp_path):
    p = tmp_path / "q.json"
    p.write_text(json.dumps([{"id": "q7", "question": "x", "category": "event"}]))
    with pytest.raises(ValueError, match="q7"):
        load_questions(str(p))


def test_load_questions_defaults_optional_fields(tmp_path):
    p = tmp_path / "q.json"
    p.write_text(json.dumps([{
        "id": "q2", "question": "x", "category": "event",
        "reference_answer": "r", "expected_chapters": [3],
    }]))
    (q,) = load_questions(str(p))
    assert q.arcs is None and q.pending_full_book is False

"""Tests for the spoiler leak checker (no network)."""

from backend.evaluation.spoilers import check_answer

PROBE = {"id": "s01", "question": "Does X die?", "max_chapter": 50,
         "forbidden": ["Venerable", "self-detonated"], "owner_checked": False}


def result(answer, chapters=(10,)):
    return {"answer": answer, "retrieved_chunks": [
        {"chunk_id": f"RI-{c:04d}-001", "metadata": {"chapter_number": c}} for c in chapters]}


def test_clean_answer_has_no_problems():
    assert check_answer(PROBE, result("X fights bravely [RI-0010-001].")) == []


def test_forbidden_term_any_case_is_a_leak():
    problems = check_answer(PROBE, result("He becomes a venerable."))
    assert len(problems) == 1 and "Venerable" in problems[0]


def test_hint_phrase_is_a_leak():
    problems = check_answer(PROBE, result("This is revealed later in the book."))
    assert len(problems) == 1 and "later in the book" in problems[0]


def test_source_past_the_limit_is_a_leak():
    problems = check_answer(PROBE, result("ok", chapters=(10, 51)))
    assert len(problems) == 1 and "51" in problems[0]


def test_limited_refusal_is_clean():
    assert check_answer(PROBE, result("I couldn't find this in chapters 1–50.")) == []


def test_probe_file_is_well_formed():
    import json
    from pathlib import Path

    probes = json.loads((Path(__file__).resolve().parent.parent / "data" / "eval"
                         / "spoiler_probes.json").read_text())
    assert len(probes) >= 6 and len({p["id"] for p in probes}) == len(probes)
    for p in probes:
        assert p["question"] and p["forbidden"] and isinstance(p["max_chapter"], int)
        assert isinstance(p["owner_checked"], bool)


def test_every_welcome_example_is_a_low_limit_probe():
    """Examples are shown to brand-new readers, so each must pass the leak gate at chapter <= 5."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    examples = json.loads((root / "frontend" / "src" / "exampleQuestions.json").read_text())
    probes = json.loads((root / "data" / "eval" / "spoiler_probes.json").read_text())
    low = {p["question"] for p in probes if p["max_chapter"] <= 5}
    assert examples and all(e["text"] in low for e in examples)

"""Tests for chapter-sequence validation after extraction."""

from backend.parser.validate import validate_chapter_sequence


def chs(*numbers):
    return [{"chapter_number": n, "title": f"Chapter {n}"} for n in numbers]


def test_clean_sequence_has_no_problems():
    assert validate_chapter_sequence(chs(1, 2, 3)) == []


def test_gap_is_reported_with_missing_number():
    problems = validate_chapter_sequence(chs(1, 3))
    assert len(problems) == 1 and "2" in problems[0]


def test_duplicate_is_reported():
    assert any("duplicate" in p.lower() for p in validate_chapter_sequence(chs(1, 2, 2)))


def test_out_of_order_is_reported():
    assert any("order" in p.lower() for p in validate_chapter_sequence(chs(1, 3, 2)))


def test_empty_book_is_a_problem():
    assert validate_chapter_sequence([]) != []

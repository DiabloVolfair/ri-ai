"""Tests for chunk_book.py validation of duplicate content."""

import importlib.util
from pathlib import Path

from tests.test_chunking_sizes import mk

_spec = importlib.util.spec_from_file_location(
    "chunk_book", Path(__file__).resolve().parent.parent / "scripts" / "chunk_book.py")
chunk_book = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chunk_book)


def link(chunks):
    for i, c in enumerate(chunks):
        c.content_hash = chunk_book.generate_content_hash(c.content)
        c.previous_chunk = chunks[i - 1].chunk_id if i else None
        c.next_chunk = chunks[i + 1].chunk_id if i < len(chunks) - 1 else None
    return chunks


def book(*chapters):
    return {"chapters": [{"chapter_number": n, "clean_content": text} for n, text in chapters]}


def test_same_text_in_two_chapters_is_allowed():
    a, b = mk(1, 1, 5), mk(2, 1, 5)  # identical content in different chapters
    result = chunk_book.run_validation(book((1, a.content), (2, b.content)), link([a, b]))
    assert result.duplicated_content_chunks == 0 and result.is_valid


def test_duplicate_within_a_chapter_is_still_an_error():
    a, b = mk(1, 1, 5), mk(1, 2, 5)
    result = chunk_book.run_validation(book((1, a.content + "\n\n" + b.content)), link([a, b]))
    assert result.duplicated_content_chunks == 1

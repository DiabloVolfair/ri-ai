"""Tests for chunk sizing: long-paragraph split and tiny-chunk merge."""

from backend.chunking.config import MAX_CHUNK_WORDS
from backend.chunking.models import Chunk, ChunkMetadata
from backend.chunking.semantic_chunker import (
    RuleBasedSemanticChunker,
    merge_tiny_chunks,
    split_long_paragraph,
)


def mk(chapter: int, index: int, words: int) -> Chunk:
    content = " ".join(["word"] * words)
    return Chunk(
        chunk_id=f"RI-{chapter:04d}-{index:03d}",
        chapter_number=chapter,
        chunk_index=index,
        content=content,
        content_hash="h",
        chunk_type="mixed",
        estimated_tokens=words,
        boundary_reason="x",
        confidence_score=1.0,
        previous_chunk=None,
        next_chunk=None,
        metadata=ChunkMetadata(
            source_file="f.epub", chapter_title=f"Chapter {chapter}", paragraph_count=1,
            character_count=len(content), word_count=words, start_paragraph=0,
            end_paragraph=0, book_id="reverend_insanity",
        ),
    )


def test_no_chunk_exceeds_max_words_even_with_giant_paragraph():
    text = " ".join(["Fang Yuan walked."] * 400)  # one 1,200-word paragraph
    chunks = RuleBasedSemanticChunker().chunk_chapter(1, "T", text, "f.epub")
    assert len(chunks) > 1
    assert all(c.metadata.word_count <= MAX_CHUNK_WORDS for c in chunks)
    assert " ".join(c.content for c in chunks).split() == text.split()


def test_split_long_paragraph_breaks_at_sentences():
    para = "A b c. " * 100  # 300 words, 100 sentences
    parts = split_long_paragraph(para.strip(), max_words=50)
    assert all(len(p.split()) <= 50 for p in parts)
    assert all(p.endswith(".") for p in parts)


def test_split_long_paragraph_hard_splits_one_huge_sentence():
    parts = split_long_paragraph(" ".join(["w"] * 120), max_words=50)
    assert [len(p.split()) for p in parts] == [50, 50, 20]


def test_tiny_chunk_merges_within_chapter_only():
    merged = merge_tiny_chunks(
        [mk(1, 1, 300), mk(1, 2, 13), mk(2, 1, 40), mk(2, 2, 300)], 100, max_words=350
    )
    assert [(c.chapter_number, c.metadata.word_count) for c in merged] == [(1, 313), (2, 340)]
    assert [c.chunk_id for c in merged] == ["RI-0001-001", "RI-0002-001"]
    assert merged[0].content_hash.startswith("sha256:")


def test_single_tiny_chunk_chapter_is_kept():
    assert len(merge_tiny_chunks([mk(5, 1, 20)], 100)) == 1


def test_merge_never_exceeds_max_words():
    # 340 + 99 would be 439: must not merge into the previous chunk
    merged = merge_tiny_chunks([mk(1, 1, 340), mk(1, 2, 99), mk(1, 3, 200)], 100, max_words=350)
    assert [c.metadata.word_count for c in merged] == [340, 299]


def test_tiny_chunk_kept_when_neither_neighbour_fits():
    merged = merge_tiny_chunks([mk(1, 1, 340), mk(1, 2, 60), mk(1, 3, 330)], 100, max_words=350)
    assert [c.metadata.word_count for c in merged] == [340, 60, 330]

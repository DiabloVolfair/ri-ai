"""Tests for the spoiler-safe (chapter-limited) prompt and neutral refusal."""

from backend.evaluation.metrics import is_refusal
from backend.generation.config import limited_fallback
from backend.generation.prompt_builder import PromptBuilder

CHUNK = {"chunk_id": "RI-0001-005", "content": "Spring Autumn Cicada reversed time.",
         "metadata": {"chapter_title": "Chapter 1", "book_id": "reverend_insanity"}}

# Snapshot of the whole-book prompt taken before spoiler mode existed: must never change
EXPECTED_UNLIMITED = 'You are a precise, context-grounded assistant for the novel \'Reverend Insanity\'.\nAnswer the user\'s question using ONLY the passages between [START OF CONTEXT] and [END OF CONTEXT].\n\nRules:\n1. Use only the passages. Do not add outside knowledge about the novel.\n2. Answer whatever the passages support. If they cover only part of the question, answer that part and say clearly which part the passages do not cover. Reply with exactly "I could not find this in the book" and nothing else only when none of the passages is relevant to the question.\n3. Cite every fact with its passage id in square brackets, e.g. [RI-0001-005], at the end of the sentence that uses it.\n4. Name characters explicitly instead of using a pronoun whenever the passages could make \'he\' or \'she\' ambiguous.\n\n[START OF CONTEXT]\nSource ID: RI-0001-005\nBook: reverend_insanity\nChapter: Chapter 1\nContent:\nSpring Autumn Cicada reversed time.\n---\n[END OF CONTEXT]\n\nUser Question: q\n\nGrounded Answer:'


def test_unlimited_prompt_is_unchanged():
    assert PromptBuilder().build([CHUNK], "q") == EXPECTED_UNLIMITED


def test_limited_prompt_has_spoiler_rule_and_limited_fallback():
    p = PromptBuilder().build([CHUNK], "q", max_chapter=412)
    assert "chapter 412" in p
    assert "I couldn't find this in chapters 1\u2013412." in p
    assert "do not say that more happens later" in p.lower()
    assert "which part the passages do not cover" not in p


def test_limited_fallback_text():
    assert limited_fallback(50) == "I couldn't find this in chapters 1\u201350."


def test_is_refusal_accepts_both_sentences():
    assert is_refusal("I could not find this in the book")
    assert is_refusal("I couldn't find this in chapters 1\u2013412.")
    assert is_refusal("i couldn't find this in chapters 1-7")
    assert not is_refusal("I couldn't find this in chapters 1\u2013412, but later...")

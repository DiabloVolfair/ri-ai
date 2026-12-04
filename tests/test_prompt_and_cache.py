"""Tests for the partial-answer prompt, the answer cache and RAGEngine caching."""

import pytest

from backend.generation import config
from backend.generation.answer_cache import AnswerCache, normalize_question
from backend.generation.prompt_builder import PromptBuilder
from backend.generation.rag_engine import RAGEngine

CHUNK = {"chunk_id": "RI-0001-005", "content": "Spring Autumn Cicada reversed time.",
         "metadata": {"chapter_title": "Chapter 1", "book_id": "reverend_insanity"}}


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k=5, max_chapter=None):
        self.calls.append((query, top_k, max_chapter))
        return [CHUNK]


class CountingLLM:
    def __init__(self, answer="It reverses time [RI-0001-005]"):
        self.calls, self.answer, self.last_usage = 0, answer, None

    def generate(self, prompt):
        self.calls += 1
        return self.answer

    def get_model_name(self):
        return "openai/gpt-oss-120b"


@pytest.fixture
def cache(tmp_path):
    return AnswerCache(str(tmp_path / "cache.sqlite"))


def test_prompt_allows_partial_answers_and_keeps_grounding():
    p = PromptBuilder().build([CHUNK], "q")
    assert "only when none of the passages" in p
    assert "[RI-0001-005]" in p
    assert config.FALLBACK_SENTENCE in p
    assert "in doubt" not in p
    assert "pronoun" in p


def test_normalize_question():
    assert normalize_question("  Who is   Fang Yuan?! ") == "who is fang yuan"


def test_cache_normalizes_question(cache):
    cache.put("Who is Fang Yuan?", None, 8, {"answer": "x"})
    assert cache.get("  who is fang yuan ", None, 8) == {"answer": "x"}


def test_cache_key_includes_max_chapter_and_top_k(cache):
    cache.put("q", None, 8, {"answer": "x"})
    assert cache.get("q", 10, 8) is None
    assert cache.get("q", None, 5) is None


def test_cache_misses_after_version_change(cache, monkeypatch):
    cache.put("q", None, 8, {"answer": "x"})
    monkeypatch.setattr(config, "PIPELINE_VERSION", "other")
    assert cache.get("q", None, 8) is None


def test_engine_uses_cache_and_skips_llm(cache):
    llm = CountingLLM()
    eng = RAGEngine(FakeRetriever(), llm, cache=cache)
    first = eng.answer_question("q")
    second = eng.answer_question("q")
    assert llm.calls == 1
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"]


def test_engine_defaults_and_passes_max_chapter():
    retriever = FakeRetriever()
    r = RAGEngine(retriever, CountingLLM()).answer_question("q", max_chapter=40)
    assert retriever.calls == [("q", 8, 40)]
    assert r["degraded"] is False and r["cached"] is False


def test_ask_request_defaults_to_eight_passages_and_keeps_range():
    from pydantic import ValidationError
    from backend.api.schemas import AskRequest

    assert AskRequest(question="q").top_k == 8
    assert AskRequest(question="q", top_k=5).top_k == 5
    with pytest.raises(ValidationError):
        AskRequest(question="q", top_k=21)


def test_engine_normalizes_fullwidth_citation_brackets():
    llm = CountingLLM("He is a twin【RI-0083-002】【RI-0078-002】.")
    r = RAGEngine(FakeRetriever(), llm).answer_question("q")
    assert r["answer"] == "He is a twin[RI-0083-002][RI-0078-002]."

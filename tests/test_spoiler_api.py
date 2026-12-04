"""Tests for spoiler-free mode in the API and engine: max_chapter, limited_to, /book."""

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.generation.answer_cache import AnswerCache
from backend.generation.rag_engine import RAGEngine

CHUNK = {"chunk_id": "RI-0001-001", "content": "text",
         "metadata": {"chapter_title": "Chapter 1", "chapter_number": 1}}


@pytest.fixture
def client():
    old = getattr(app.state, "rag_engine", None)
    yield TestClient(app)
    app.state.rag_engine = old


class RecordingEngine:
    def __init__(self, last=2237):
        self.calls = []
        self.retriever = type("R", (), {"last_chapter": lambda self_: last})()

    def answer_question(self, question, top_k=8, max_chapter=None):
        self.calls.append(max_chapter)
        return {"question": question, "answer": "a", "retrieved_chunks": [CHUNK],
                "degraded": False, "cached": False, "limited_to": max_chapter}


class FakeRetriever:
    def __init__(self, last=2237):
        self.last = last

    def last_chapter(self):
        return self.last

    def retrieve(self, query, top_k=8, max_chapter=None):
        return [CHUNK]


class PromptCapturingLLM:
    def __init__(self):
        self.prompts, self.last_usage = [], None

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "answer [RI-0001-001]"

    def get_model_name(self):
        return "openai/gpt-oss-120b"


def test_ask_passes_max_chapter_and_echoes_limit(client):
    app.state.rag_engine = eng = RecordingEngine()
    r = client.post("/ask", json={"question": "q", "max_chapter": 412})
    assert r.status_code == 200 and eng.calls == [412]
    assert r.json()["limited_to"] == 412


def test_ask_without_limit_reports_none(client):
    app.state.rag_engine = RecordingEngine()
    r = client.post("/ask", json={"question": "q"})
    assert r.status_code == 200 and r.json()["limited_to"] is None


@pytest.mark.parametrize("bad", [0, -3, 4.5, "abc"])
def test_ask_rejects_bad_max_chapter(client, bad):
    app.state.rag_engine = eng = RecordingEngine()
    r = client.post("/ask", json={"question": "q", "max_chapter": bad})
    assert r.status_code == 422 and eng.calls == []


def test_book_reports_last_chapter(client):
    app.state.rag_engine = RecordingEngine(last=2237)
    r = client.get("/book")
    assert r.json() == {"title": "Reverend Insanity", "last_chapter": 2237}


def test_engine_limit_reaches_prompt_and_result():
    llm = PromptCapturingLLM()
    r = RAGEngine(FakeRetriever(), llm).answer_question("q", max_chapter=50)
    assert r["limited_to"] == 50 and "chapters 1–50" in llm.prompts[0]


def test_limit_at_last_indexed_chapter_keeps_spoiler_rule():
    # The index can end before the novel does: a reader at the last indexed chapter must
    # still get the spoiler-safe prompt (the model may know later chapters).
    llm = PromptCapturingLLM()
    r = RAGEngine(FakeRetriever(last=2237), llm).answer_question("q", max_chapter=2237)
    assert r["limited_to"] == 2237 and "chapters 1\u20132237" in llm.prompts[0]


def test_limit_past_last_indexed_chapter_keeps_spoiler_rule():
    llm = PromptCapturingLLM()
    r = RAGEngine(FakeRetriever(last=2237), llm).answer_question("q", max_chapter=2300)
    assert r["limited_to"] == 2300 and "do not say that more happens later" in llm.prompts[0].lower()


def test_cached_whole_book_answer_not_served_to_limited_reader(tmp_path):
    llm = PromptCapturingLLM()
    eng = RAGEngine(FakeRetriever(), llm, cache=AnswerCache(str(tmp_path / "c.sqlite")))
    eng.answer_question("Does X die?")
    r = eng.answer_question("Does X die?", max_chapter=50)
    assert len(llm.prompts) == 2 and r["cached"] is False

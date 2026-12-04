"""Tests for rate-limit retry, 8B fallback and the 503 'busy' response."""

import pytest
from fastapi.testclient import TestClient

from backend.generation.llm_provider import RateLimitedError
from backend.generation.rag_engine import RAGEngine, ServiceBusyError

CHUNK = {"chunk_id": "RI-0001-001", "content": "text",
         "metadata": {"chapter_title": "Chapter 1"}}


class FakeRetriever:
    def retrieve(self, query, top_k=8, max_chapter=None):
        return [CHUNK]


class ScriptedLLM:
    """Returns or raises the scripted outcomes in order."""

    def __init__(self, outcomes, model="openai/gpt-oss-120b"):
        self.outcomes, self.calls, self.model = list(outcomes), 0, model
        self.last_usage = None

    def generate(self, prompt):
        self.calls += 1
        out = self.outcomes.pop(0)
        if out == 429:
            raise RateLimitedError("rate limited")
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 1, "model": self.model}
        return out

    def get_model_name(self):
        return self.model


def engine(primary, fallback=None):
    return RAGEngine(FakeRetriever(), primary, fallback_llm=fallback, retry_delay_s=0)


def test_retry_then_success_not_degraded():
    primary = ScriptedLLM([429, "ok"])
    r = engine(primary).answer_question("q")
    assert r["answer"] == "ok" and r["degraded"] is False and primary.calls == 2


def test_fallback_marks_degraded():
    fallback = ScriptedLLM(["small ok"], model="openai/gpt-oss-20b")
    r = engine(ScriptedLLM([429, 429]), fallback).answer_question("q")
    assert r["answer"] == "small ok" and r["degraded"] is True
    assert [u["model"] for u in r["usage"]] == ["openai/gpt-oss-20b"]


def test_all_limited_raises_busy():
    with pytest.raises(ServiceBusyError):
        engine(ScriptedLLM([429, 429]), ScriptedLLM([429])).answer_question("q")


def test_no_fallback_configured_raises_busy():
    with pytest.raises(ServiceBusyError):
        engine(ScriptedLLM([429, 429])).answer_question("q")


def test_degraded_answers_are_not_cached(tmp_path):
    from backend.generation.answer_cache import AnswerCache

    cache = AnswerCache(str(tmp_path / "c.sqlite"))
    eng = RAGEngine(FakeRetriever(), ScriptedLLM([429, 429, "full"]),
                    cache=cache, fallback_llm=ScriptedLLM(["small"]), retry_delay_s=0)
    assert eng.answer_question("q")["degraded"] is True
    assert eng.answer_question("q")["answer"] == "full"


def test_groq_rate_limit_maps_to_rate_limited_error():
    from types import SimpleNamespace as NS
    import groq
    import httpx
    from backend.generation.groq_provider import GroqProvider

    def raise_429(**kw):
        req = httpx.Request("POST", "https://api.groq.com")
        raise groq.RateLimitError("slow down", response=httpx.Response(429, request=req),
                                  body=None)

    p = GroqProvider(api_key="test-key")
    p.client = NS(chat=NS(completions=NS(create=raise_429)))
    with pytest.raises(RateLimitedError):
        p.generate("x")


def test_api_returns_503_when_busy():
    from backend.api.main import app

    class BusyEngine:
        def answer_question(self, question, top_k=8, max_chapter=None):
            raise ServiceBusyError()

    app.state.rag_engine = BusyEngine()
    r = TestClient(app).post("/ask", json={"question": "q"})
    assert r.status_code == 503
    assert r.json()["detail"] == "LoreForge is busy right now. Please try again in a minute."


def test_api_response_includes_degraded_flag():
    from backend.api.main import app

    class DegradedEngine:
        def answer_question(self, question, top_k=8, max_chapter=None):
            return {"question": question, "answer": "a", "retrieved_chunks": [CHUNK],
                    "degraded": True, "cached": False}

    app.state.rag_engine = DegradedEngine()
    r = TestClient(app).post("/ask", json={"question": "q"})
    assert r.status_code == 200 and r.json()["degraded"] is True


def test_groq_client_has_sdk_retries_disabled():
    from backend.generation.groq_provider import GroqProvider

    assert GroqProvider(api_key="test-key").client.max_retries == 0


@pytest.mark.parametrize("make_error", ["status_503", "timeout", "connection"])
def test_transient_groq_errors_map_to_rate_limited_error(make_error):
    from types import SimpleNamespace as NS
    import groq
    import httpx
    from backend.generation.groq_provider import GroqProvider

    req = httpx.Request("POST", "https://api.groq.com")

    def boom(**kw):
        if make_error == "status_503":
            raise groq.InternalServerError("over capacity",
                                           response=httpx.Response(503, request=req), body=None)
        if make_error == "timeout":
            raise groq.APITimeoutError(request=req)
        raise groq.APIConnectionError(request=req)

    p = GroqProvider(api_key="test-key")
    p.client = NS(chat=NS(completions=NS(create=boom)))
    with pytest.raises(RateLimitedError):
        p.generate("x")


def test_planner_swallows_any_error():
    from backend.generation.planner import QueryPlanner

    class Broken:
        def generate(self, prompt):
            raise RuntimeError("bad request")

    assert QueryPlanner(Broken()).plan("How did X change?") == []


def test_fallback_records_the_primary_error():
    fallback = ScriptedLLM(["small ok"], model="openai/gpt-oss-20b")
    r = engine(ScriptedLLM([429, 429]), fallback).answer_question("q")
    assert r["fallback_reason"] == "RateLimitedError: rate limited"


def test_eval_row_keeps_fallback_reason():
    from backend.evaluation.dataset import EvalQuestion
    from backend.evaluation.runner import run_eval

    class Eng:
        llm_provider = None

        def answer_question(self, question, top_k=8):
            return {"answer": "a", "retrieved_chunks": [CHUNK], "degraded": True,
                    "fallback_reason": "RateLimitedError: tpm", "usage": []}

    q = EvalQuestion("q1", "x", "event", "r", [1])
    row = run_eval([q], None, Eng(), None, mode="full")["rows"][0]
    assert row["fallback_reason"] == "RateLimitedError: tpm"

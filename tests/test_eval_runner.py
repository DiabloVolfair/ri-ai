"""Tests for the evaluation runner, grader and cost accounting (no network)."""

import pytest

from backend.evaluation.dataset import EvalQuestion
from backend.evaluation.grader import grade_answer
from backend.evaluation.runner import chapter_of, run_eval


def q(qid="q1", category="character", chapters=(12,), pending=False):
    return EvalQuestion(qid, "Who?", category, "ref", list(chapters), None, pending)


class FakeRetriever:
    def __init__(self, chapters=(12,)):
        self.chapters = chapters

    def retrieve(self, query, top_k=5):
        return [{"chunk_id": f"RI-{c:04d}-001", "score": 1.0, "content": "x", "metadata": {}}
                for c in self.chapters][:top_k]


class FakeLLM:
    def __init__(self, text, usage=None):
        self.text, self.last_usage = text, usage

    def generate(self, prompt):
        return self.text

    def get_model_name(self):
        return "llama-3.1-8b-instant"


class FakeEngine:
    def __init__(self, usage, answer="He is X [RI-0012-001]"):
        self.llm_provider = FakeLLM(answer, usage)
        self.answer = answer

    def answer_question(self, question, top_k=8):
        return {"question": question, "answer": self.answer,
                "retrieved_chunks": FakeRetriever().retrieve(question)}


def test_chapter_of_reads_metadata_then_chunk_id():
    assert chapter_of({"chunk_id": "RI-0412-003", "metadata": {}}) == 412
    assert chapter_of({"chunk_id": "x", "metadata": {"chapter_number": 7}}) == 7


def test_search_mode_makes_no_llm_calls():
    result = run_eval([q()], FakeRetriever(chapters=[12]), None, None, mode="search")
    assert result["cost_usd"] == 0
    assert result["summary"]["character"]["search_hit_rate"] == 1.0


def test_pending_full_book_questions_are_skipped():
    result = run_eval([q(), q("q2", pending=True)], FakeRetriever(), None, None, mode="search")
    assert [r["id"] for r in result["rows"]] == ["q1"]


def test_full_mode_sums_cost_from_usage():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 0,
             "model": "llama-3.3-70b-versatile"}
    grader = FakeLLM("CORRECT", {"prompt_tokens": 0, "completion_tokens": 0,
                                 "model": "llama-3.1-8b-instant"})
    result = run_eval([q()], FakeRetriever(), FakeEngine(usage), grader, mode="full")
    assert result["cost_usd"] == pytest.approx(0.59, rel=0.01)
    assert result["summary"]["character"]["answer_correct"] == 1


def test_not_in_book_refusal_counts_as_correct_without_grader_call():
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model": "llama-3.3-70b-versatile"}
    engine = FakeEngine(usage, answer="I could not find this in the book")
    grader = FakeLLM("INCORRECT")
    result = run_eval([q(category="not_in_book", chapters=())], FakeRetriever(), engine,
                      grader, mode="full")
    assert result["summary"]["not_in_book"]["answer_correct"] == 1


def test_grade_answer_parses_verdict():
    assert grade_answer(FakeLLM("CORRECT - matches"), q(), "x") is True
    assert grade_answer(FakeLLM("incorrect"), q(), "x") is False
    assert grade_answer(FakeLLM(""), q(), "x") is False


def test_groq_provider_records_last_usage():
    from types import SimpleNamespace as NS
    from backend.generation.groq_provider import GroqProvider

    p = GroqProvider(model_name="llama-3.3-70b-versatile", api_key="test-key")
    resp = NS(choices=[NS(message=NS(content=" hi "))],
              usage=NS(prompt_tokens=11, completion_tokens=3))
    p.client = NS(chat=NS(completions=NS(create=lambda **kw: resp)))
    assert p.generate("x") == "hi"
    assert p.last_usage == {"prompt_tokens": 11, "completion_tokens": 3,
                            "model": "llama-3.3-70b-versatile"}


class BusyThenOkEngine(FakeEngine):
    def __init__(self):
        super().__init__({"prompt_tokens": 1_000_000, "completion_tokens": 0,
                          "model": "llama-3.3-70b-versatile"})
        self.n = 0

    def answer_question(self, question, top_k=8):
        from backend.generation.rag_engine import ServiceBusyError
        self.n += 1
        if self.n == 1:
            raise ServiceBusyError()
        return super().answer_question(question, top_k)


def test_full_run_survives_busy_question_and_keeps_cost():
    grader = FakeLLM("CORRECT")
    result = run_eval([q("q1"), q("q2")], FakeRetriever(), BusyThenOkEngine(), grader,
                      mode="full")
    rows = {r["id"]: r for r in result["rows"]}
    assert "error" in rows["q1"] and rows["q2"]["answer_correct"] is True
    assert result["cost_usd"] == pytest.approx(0.59, rel=0.01)
    assert result["summary"]["ALL"]["errors"] == 1


def test_degraded_answers_are_flagged_and_not_counted_correct():
    class DegradedEngine(FakeEngine):
        def answer_question(self, question, top_k=8):
            return dict(super().answer_question(question, top_k), degraded=True)

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model": "llama-3.1-8b-instant"}
    result = run_eval([q()], FakeRetriever(), DegradedEngine(usage), FakeLLM("CORRECT"),
                      mode="full")
    assert result["rows"][0]["degraded"] is True
    assert result["summary"]["character"]["answer_correct"] == 0
    assert result["summary"]["ALL"]["degraded"] == 1


def test_grader_failure_is_recorded_not_fatal():
    class BrokenGrader(FakeLLM):
        def generate(self, prompt):
            raise RuntimeError("grader down")

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model": "llama-3.3-70b-versatile"}
    result = run_eval([q()], FakeRetriever(), FakeEngine(usage), BrokenGrader("x"), mode="full")
    assert "error" in result["rows"][0]

"""Tests for the gpt-oss model switch: reasoning effort, IPv4, cache key, eval pacing."""

from types import SimpleNamespace as NS

import pytest

from backend.generation import config
from backend.generation.groq_provider import GroqProvider


def capture_provider(model):
    p = GroqProvider(model_name=model, api_key="test-key")
    seen = {}

    def create(**kw):
        seen.update(kw)
        return NS(choices=[NS(message=NS(content="ok"))],
                  usage=NS(prompt_tokens=1, completion_tokens=1))

    p.client = NS(chat=NS(completions=NS(create=create)))
    return p, seen


def test_default_models_are_gpt_oss():
    assert config.GROQ_MODEL_NAME == "openai/gpt-oss-120b"
    assert config.FALLBACK_MODEL_NAME == "openai/gpt-oss-20b"


def test_gpt_oss_requests_low_reasoning():
    p, seen = capture_provider("openai/gpt-oss-120b")
    p.generate("x")
    assert seen["reasoning_effort"] == "low"


def test_other_models_get_no_reasoning_param():
    p, seen = capture_provider("qwen/qwen3.8-27b")
    p.generate("x")
    assert "reasoning_effort" not in seen


def test_groq_client_connects_over_ipv4():
    p = GroqProvider(api_key="test-key")
    pool = p.client._client._transport._pool
    assert pool._local_address == "0.0.0.0"


def test_pipeline_version_includes_answer_model():
    assert config.GROQ_MODEL_NAME in config.PIPELINE_VERSION


def test_eval_prices_cover_new_models():
    from backend.evaluation.config import GRADER_MODEL, PRICES_PER_M

    assert PRICES_PER_M["openai/gpt-oss-120b"] == (0.33, 0.71)
    assert PRICES_PER_M["openai/gpt-oss-20b"] == (0.17, 0.36)
    assert GRADER_MODEL == "openai/gpt-oss-20b"


def test_run_eval_paces_between_questions():
    from backend.evaluation.runner import run_eval
    from tests.test_eval_runner import FakeRetriever, q

    sleeps = []
    run_eval([q("q1"), q("q2"), q("q3")], FakeRetriever(), None, None, mode="search",
             pace_s=30, sleep=sleeps.append)
    assert sleeps == [30, 30]

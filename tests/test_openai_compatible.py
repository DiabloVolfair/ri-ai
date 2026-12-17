"""Tests for the OpenAI-compatible provider (DeepInfra) and LLM_PROVIDER selection."""

import json

import httpx
import pytest

from backend.generation.config import FALLBACK_SENTENCE
from backend.generation.llm_provider import RateLimitedError
from backend.generation.openai_compatible_provider import OpenAICompatibleProvider

BASE = "https://api.deepinfra.com/v1/openai"


def provider_with(handler, model="openai/gpt-oss-120b"):
    p = OpenAICompatibleProvider(model_name=model, api_key="test-key", base_url=BASE)
    p.client = httpx.Client(transport=httpx.MockTransport(handler))
    return p


def ok_response(content="An answer [RI-1]"):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    })


def test_sends_openai_style_request_and_parses_answer():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return ok_response()

    p = provider_with(handler)
    assert p.generate("prompt text") == "An answer [RI-1]"
    assert seen["url"] == BASE + "/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["messages"] == [{"role": "user", "content": "prompt text"}]
    assert body["temperature"] == 0.0
    assert body["reasoning_effort"] == "low"
    assert p.last_usage == {"prompt_tokens": 100, "completion_tokens": 20,
                            "model": "openai/gpt-oss-120b"}


def test_non_gpt_oss_model_gets_no_reasoning_param():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return ok_response()

    provider_with(handler, model="meta-llama/Llama-3.3-70B-Instruct").generate("x")
    assert "reasoning_effort" not in seen["body"]


def test_empty_content_returns_fallback_sentence():
    p = provider_with(lambda r: ok_response(content=None))
    assert p.generate("x") == FALLBACK_SENTENCE


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_rate_limit_and_server_errors_map_to_rate_limited(status):
    p = provider_with(lambda r: httpx.Response(status, json={"error": "busy"}))
    with pytest.raises(RateLimitedError):
        p.generate("x")


@pytest.mark.parametrize("exc", [httpx.ReadTimeout, httpx.ConnectError])
def test_network_errors_map_to_rate_limited(exc):
    def handler(request):
        raise exc("boom", request=request)

    with pytest.raises(RateLimitedError):
        provider_with(handler).generate("x")


def test_bad_request_is_a_plain_error():
    p = provider_with(lambda r: httpx.Response(400, json={"error": "bad model"}))
    with pytest.raises(RuntimeError) as err:
        p.generate("x")
    assert not isinstance(err.value, RateLimitedError)


def test_missing_key_is_reported():
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        OpenAICompatibleProvider(model_name="m", api_key="", base_url=BASE,
                                 key_env="DEEPINFRA_API_KEY")


def test_client_connects_over_ipv4():
    p = OpenAICompatibleProvider(model_name="m", api_key="k", base_url=BASE)
    assert p.client._transport._pool._local_address == "0.0.0.0"


def test_llm_provider_env_selects_deepinfra(monkeypatch):
    from backend.generation.providers import make_llm

    monkeypatch.setenv("LLM_PROVIDER", "deepinfra")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "di-key")
    llm = make_llm("openai/gpt-oss-20b", max_tokens=400)
    assert isinstance(llm, OpenAICompatibleProvider)
    assert llm.base_url == BASE
    assert llm.max_tokens == 400
    assert llm.get_model_name() == "openai/gpt-oss-20b"


def test_default_provider_is_groq(monkeypatch):
    from backend.generation.groq_provider import GroqProvider
    from backend.generation.providers import make_llm

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "g-key")
    assert isinstance(make_llm("openai/gpt-oss-120b"), GroqProvider)


def test_unknown_provider_is_rejected(monkeypatch):
    from backend.generation.providers import make_llm

    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        make_llm("m")


def test_eval_key_only_overrides_groq(monkeypatch):
    from backend.generation.providers import eval_api_key

    monkeypatch.setenv("GROQ_EVAL_API_KEY", "eval-key")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert eval_api_key() == "eval-key"
    monkeypatch.setenv("LLM_PROVIDER", "deepinfra")
    assert eval_api_key() is None


def test_cache_key_depends_on_provider(monkeypatch):
    from backend.generation.answer_cache import AnswerCache

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    groq_key = AnswerCache._key("q", None, 8)
    monkeypatch.setenv("LLM_PROVIDER", "deepinfra")
    assert AnswerCache._key("q", None, 8) != groq_key

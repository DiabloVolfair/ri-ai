"""LLM provider for any OpenAI-compatible chat API (DeepInfra, OpenRouter, ...)."""

from typing import Optional

import httpx

from backend.generation.config import FALLBACK_SENTENCE, MAX_TOKENS, REASONING_EFFORT, TEMPERATURE
from backend.generation.llm_provider import LLMProvider, RateLimitedError


class OpenAICompatibleProvider(LLMProvider):
    """Calls {base_url}/chat/completions with a bearer key. No retries: RAGEngine owns them."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str],
        base_url: str,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
        key_env: str = "API key",
    ):
        if not api_key or not api_key.strip():
            raise RuntimeError(f"Missing {key_env}. Add it to your .env file.")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._headers = {"Authorization": f"Bearer {api_key.strip()}"}
        # IPv4 only: on networks with a broken IPv6 route, requests otherwise hang
        self.client = httpx.Client(
            transport=httpx.HTTPTransport(local_address="0.0.0.0"), timeout=60.0
        )
        self.last_usage: Optional[dict] = None

    def generate(self, prompt: str) -> str:
        body = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.model_name.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = REASONING_EFFORT
        try:
            r = self.client.post(f"{self.base_url}/chat/completions",
                                 json=body, headers=self._headers)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise RateLimitedError(f"LLM host unavailable ({self.model_name}): {e}") from e
        if r.status_code == 429 or r.status_code >= 500:
            raise RateLimitedError(f"LLM host busy ({self.model_name}): HTTP {r.status_code}")
        if r.status_code != 200:
            raise RuntimeError(f"LLM request failed ({self.model_name}): "
                               f"HTTP {r.status_code} {r.text[:300]}")

        data = r.json()
        usage = data.get("usage") or {}
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "model": self.model_name,
        }
        content = data["choices"][0]["message"].get("content")
        return content.strip() if content else FALLBACK_SENTENCE

    def get_model_name(self) -> str:
        return self.model_name

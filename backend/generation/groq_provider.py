"""Groq Cloud API provider implementation for text generation."""

import os
from typing import Optional
import groq
from groq import Groq

import httpx

from backend.generation.config import (
    GROQ_MODEL_NAME,
    MAX_TOKENS,
    REASONING_EFFORT,
    TEMPERATURE,
)
from backend.generation.llm_provider import LLMProvider, RateLimitedError


class GroqProvider(LLMProvider):
    """Concrete implementation of LLMProvider executing model queries via Groq Cloud API."""

    def __init__(
        self,
        model_name: str = GROQ_MODEL_NAME,
        api_key: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ):
        """Initializes the Groq API provider.

        Args:
            model_name: Groq model identifier to target.
            api_key: Optional Groq API key override. If not supplied, reads GROQ_API_KEY from environment.
            max_tokens: Maximum tokens in generated completion.
            temperature: Creativity/deterministic parameter (0.0 to 1.0).
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature

        # Resolve API key from arguments or environment
        resolved_key = api_key or os.environ.get("GROQ_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise RuntimeError(
                "Missing GROQ_API_KEY configuration. "
                "Ensure that GROQ_API_KEY is defined in your environment or active .env file."
            )

        # Initialize official Groq SDK client
        # SDK retries off: RAGEngine owns retry/fallback, so 429s never stall for minutes
        # IPv4 only: on networks with a broken IPv6 route, requests otherwise hang
        http_client = httpx.Client(
            transport=httpx.HTTPTransport(local_address="0.0.0.0"), timeout=60.0
        )
        self.client = Groq(api_key=resolved_key, max_retries=0, http_client=http_client)

        # Token usage of the most recent generate() call (None before the first call)
        self.last_usage: Optional[dict] = None

    def generate(self, prompt: str) -> str:
        """Submits user prompt context to Groq and retrieves the completion response.

        Args:
            prompt: Formatted grounded text prompt.

        Returns:
            str: Generated text answer.
        """
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **self._extra_params(),
            )
            
            usage = getattr(chat_completion, "usage", None)
            self.last_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "model": self.model_name,
            }

            content = chat_completion.choices[0].message.content
            if content is None:
                return "I could not find this in the book"
            
            return content.strip()
            
        except groq.RateLimitError as e:
            raise RateLimitedError(f"Groq rate limit reached ({self.model_name}): {e}") from e
        except (groq.APITimeoutError, groq.APIConnectionError, groq.InternalServerError) as e:
            # Temporary upstream trouble: same retry -> fallback -> 503 path as a rate limit
            raise RateLimitedError(f"Groq unavailable ({self.model_name}): {e}") from e
        except Exception as e:
            raise RuntimeError(f"Failed to generate text using Groq Cloud API: {e}")

    def _extra_params(self) -> dict:
        """Model-specific request options (reasoning effort for gpt-oss models)."""
        if self.model_name.startswith("openai/gpt-oss"):
            return {"reasoning_effort": REASONING_EFFORT}
        return {}

    def get_model_name(self) -> str:
        """Returns the active model name being targeted.

        Returns:
            str: Model name identifier.
        """
        return self.model_name

"""Picks the LLM host from the LLM_PROVIDER env var (default: groq)."""

import os
from typing import Optional

from backend.generation.config import MAX_TOKENS
from backend.generation.llm_provider import LLMProvider

# name -> (OpenAI-compatible base URL, env var holding the key)
OPENAI_COMPATIBLE = {
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def provider_name() -> str:
    return os.environ.get("LLM_PROVIDER", "groq").strip().lower() or "groq"


def make_llm(model_name: str, max_tokens: int = MAX_TOKENS,
             api_key: Optional[str] = None) -> LLMProvider:
    """LLM client for the configured host; api_key overrides the host's env key."""
    name = provider_name()
    if name == "groq":
        from backend.generation.groq_provider import GroqProvider
        return GroqProvider(model_name=model_name, api_key=api_key, max_tokens=max_tokens)
    if name in OPENAI_COMPATIBLE:
        from backend.generation.openai_compatible_provider import OpenAICompatibleProvider
        base_url, key_env = OPENAI_COMPATIBLE[name]
        return OpenAICompatibleProvider(model_name=model_name,
                                        api_key=api_key or os.environ.get(key_env),
                                        base_url=base_url, max_tokens=max_tokens,
                                        key_env=key_env)
    choices = ", ".join(["groq", *OPENAI_COMPATIBLE])
    raise RuntimeError(f"Unknown LLM_PROVIDER '{name}'. Use one of: {choices}.")


def eval_api_key() -> Optional[str]:
    """Separate eval key (GROQ_EVAL_API_KEY) applies to Groq only."""
    return os.environ.get("GROQ_EVAL_API_KEY") or None if provider_name() == "groq" else None

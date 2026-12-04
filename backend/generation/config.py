"""Configuration settings for the RAG Answer Generation Engine."""

from pathlib import Path


# Groq Cloud LLM settings
# Groq retired the Llama 3.x models (Dec 2026); gpt-oss are reasoning models
GROQ_MODEL_NAME: str = "openai/gpt-oss-120b"

# Small model: fallback answers, routing/planning, eval grading
FALLBACK_MODEL_NAME: str = "openai/gpt-oss-20b"

# Thinking budget for reasoning models (low keeps answers fast and cheap)
REASONING_EFFORT: str = "low"

# Token generation constraints
MAX_TOKENS: int = 1024

# Temperature (set to 0.0 for deterministic, strictly grounded answers)
TEMPERATURE: float = 0.0

# Retrieval constraints
DEFAULT_K_CHUNKS: int = 8

# Exact sentence the model must use when nothing relevant was found
FALLBACK_SENTENCE: str = "I could not find this in the book"


def limited_fallback(max_chapter: int) -> str:
    """Neutral refusal for a chapter-limited question (identical whether or not it is answered later)."""
    return f"I couldn't find this in chapters 1\u2013{max_chapter}."

# Bump when the prompt wording changes (invalidates cached answers)
PROMPT_VERSION: str = "3"


def _pipeline_version() -> str:
    """Chunking rules + index build time + prompt version + answer model."""
    from backend.chunking.config import RULE_SET_VERSION
    from backend.retrieval.config import DEFAULT_INDEX_PATH

    index = Path(DEFAULT_INDEX_PATH)
    built = int(index.stat().st_mtime) if index.exists() else 0
    return f"{RULE_SET_VERSION}|{built}|p{PROMPT_VERSION}|{GROQ_MODEL_NAME}"


# Part of every answer-cache key, so a rebuild or prompt change never serves stale answers
PIPELINE_VERSION: str = _pipeline_version()

# Answer cache location
ANSWER_CACHE_PATH: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "answer_cache.sqlite")

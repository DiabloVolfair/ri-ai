"""Configuration settings for the RAG Answer Generation Engine."""

from pathlib import Path


# Groq Cloud LLM settings
GROQ_MODEL_NAME: str = "llama-3.3-70b-versatile"

# Small model: fallback answers, routing/planning, eval grading
FALLBACK_MODEL_NAME: str = "llama-3.1-8b-instant"

# Token generation constraints
MAX_TOKENS: int = 1024

# Temperature (set to 0.0 for deterministic, strictly grounded answers)
TEMPERATURE: float = 0.0

# Retrieval constraints
DEFAULT_K_CHUNKS: int = 8

# Exact sentence the model must use when nothing relevant was found
FALLBACK_SENTENCE: str = "I could not find this in the book"

# Bump when the prompt wording changes (invalidates cached answers)
PROMPT_VERSION: str = "2"


def _pipeline_version() -> str:
    """Chunking rules + index build time + prompt version; changes on any rebuild."""
    from backend.chunking.config import RULE_SET_VERSION
    from backend.retrieval.config import DEFAULT_INDEX_PATH

    index = Path(DEFAULT_INDEX_PATH)
    built = int(index.stat().st_mtime) if index.exists() else 0
    return f"{RULE_SET_VERSION}|{built}|p{PROMPT_VERSION}"


# Part of every answer-cache key, so a rebuild or prompt change never serves stale answers
PIPELINE_VERSION: str = _pipeline_version()

# Answer cache location
ANSWER_CACHE_PATH: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "answer_cache.sqlite")

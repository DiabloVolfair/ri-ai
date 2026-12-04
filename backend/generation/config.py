"""Configuration settings for the RAG Answer Generation Engine."""

# Groq Cloud LLM settings
GROQ_MODEL_NAME: str = "llama-3.3-70b-versatile"

# Token generation constraints
MAX_TOKENS: int = 1024

# Temperature (set to 0.0 for deterministic, strictly grounded answers)
TEMPERATURE: float = 0.0

# Retrieval constraints
DEFAULT_K_CHUNKS: int = 5

# Exact sentence the model must use when nothing relevant was found
FALLBACK_SENTENCE: str = "I could not find this in the book"

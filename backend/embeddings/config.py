"""Configuration constants for the embedding generation engine."""

# Embedding Model and Provider Settings
EMBEDDING_PROVIDER: str = "sentence_transformer"
EMBEDDING_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"

# Dimension size (matches BAAI/bge-large-en-v1.5)
EMBEDDING_DIMENSION: int = 1024

# Processing parameters
BATCH_SIZE: int = 32
DEVICE: str = "auto"  # Options: "auto", "cpu", "cuda"
NORMALIZE_EMBEDDINGS: bool = True
MAX_SEQUENCE_LENGTH: int = 512

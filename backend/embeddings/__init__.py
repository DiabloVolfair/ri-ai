"""Embeddings engine module for generating vector embeddings of knowledge chunks."""

from backend.embeddings.config import (
    BATCH_SIZE,
    DEVICE,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PROVIDER,
    MAX_SEQUENCE_LENGTH,
    NORMALIZE_EMBEDDINGS,
)
from backend.embeddings.embedding_engine import EmbeddingEngine
from backend.embeddings.models import (
    EmbeddingRecord,
    EmbeddingRecordMetadata,
    EmbeddingsResult,
    RootEmbeddingMetadata,
)
from backend.embeddings.provider import EmbeddingProvider
from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
from backend.embeddings.validators import validate_embeddings

__all__ = [
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_DIMENSION",
    "BATCH_SIZE",
    "DEVICE",
    "NORMALIZE_EMBEDDINGS",
    "MAX_SEQUENCE_LENGTH",
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "EmbeddingEngine",
    "EmbeddingRecord",
    "EmbeddingRecordMetadata",
    "RootEmbeddingMetadata",
    "EmbeddingsResult",
    "validate_embeddings",
]

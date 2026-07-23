"""Data models and serialization structures for the embedding engine."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class EmbeddingRecordMetadata:
    """Metadata tracking for a specific chunk's embedding.

    Attributes:
        model: Name of the embedding model used.
        model_version: Version identifier of the model.
        dimension: Length of the generated vector.
        normalized: True if vector was L2-normalized.
        generated_at: ISO timestamp of generation.
    """

    model: str
    model_version: str
    dimension: int
    normalized: bool
    generated_at: str


@dataclass
class EmbeddingRecord:
    """Represents a generated embedding for a single text chunk.

    Attributes:
        chunk_id: Unique stable identifier of the source chunk.
        embedding: List of float values representing the vector embedding.
        embedding_metadata: Detailed tracking metadata for the embedding.
        quantized_embedding: Future compatibility placeholder for quantized vector.
        index_id: Future compatibility placeholder for vector index ID.
        vector_store: Future compatibility placeholder for target vector store.
    """

    chunk_id: str
    embedding: List[float]
    embedding_metadata: EmbeddingRecordMetadata
    quantized_embedding: Optional[List[int]] = None
    index_id: Optional[str] = None
    vector_store: Optional[str] = None
    book_id: str = "reverend_insanity"


@dataclass
class RootEmbeddingMetadata:
    """Global metadata describing the generated embeddings file.

    Attributes:
        model: Name of the embedding model.
        provider: Provider identifier (e.g. 'sentence_transformer').
        dimension: Dimensionality of the vectors.
        normalized: True if L2-normalization was applied.
        total_embeddings: Total number of embeddings.
        generated_at: ISO timestamp of creation.
    """

    model: str
    provider: str
    dimension: int
    normalized: bool
    total_embeddings: int
    generated_at: str


@dataclass
class EmbeddingsResult:
    """Root serialization structure for the knowledge_embeddings.json output.

    Attributes:
        schema_version: Version of the embeddings output schema format.
        embedding_metadata: Global metadata properties.
        processing_history: Processing history tracker for traceability.
        embeddings: List of individual embedding records.
    """

    schema_version: str
    embedding_metadata: RootEmbeddingMetadata
    processing_history: List[Dict[str, Any]]
    embeddings: List[EmbeddingRecord]

    def to_dict(self) -> Dict[str, Any]:
        """Converts the embeddings result structure to a dictionary.

        Returns:
            Dict[str, Any]: Dictionary representation of the object.
        """
        return asdict(self)

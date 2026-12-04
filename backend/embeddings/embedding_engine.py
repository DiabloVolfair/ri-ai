"""Orchestrates embedding generation using an abstract provider interface."""

import datetime
from typing import Any, Dict, List

from backend.embeddings.models import EmbeddingRecord, EmbeddingRecordMetadata
from backend.embeddings.provider import EmbeddingProvider


class EmbeddingEngine:
    """Manages the process of mapping chunks to their generated embeddings."""

    def __init__(self, provider: EmbeddingProvider, batch_size: int = 32):
        """Initializes the EmbeddingEngine.

        Args:
            provider: Concrete implementation of EmbeddingProvider.
            batch_size: Number of chunks to embed concurrently in a batch.
        """
        self.provider = provider
        self.batch_size = batch_size

    def generate_embeddings(
        self,
        chunks: List[Dict[str, Any]],
        normalize_embeddings: bool = True,
    ) -> List[EmbeddingRecord]:
        """Generates embedding records for a list of chunk data.

        Args:
            chunks: List of chunk dicts (each containing 'chunk_id' and 'content').
            normalize_embeddings: Flag indicating whether vectors are normalized.

        Returns:
            List[EmbeddingRecord]: Collection of generated embedding records.
        """
        records: List[EmbeddingRecord] = []
        if not chunks:
            return records

        model_name = self.provider.get_model_name()
        dimension = self.provider.get_dimension()
        generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

        chunk_ids = [c["chunk_id"] for c in chunks]
        texts = [c.get("embed_text") or c["content"] for c in chunks]
        book_ids = [c.get("metadata", {}).get("book_id", "reverend_insanity") for c in chunks]
        total_chunks = len(chunks)

        # Batch iteration
        for i in range(0, total_chunks, self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            batch_ids = chunk_ids[i : i + self.batch_size]
            batch_book_ids = book_ids[i : i + self.batch_size]

            # Generate vectors
            batch_vectors = self.provider.embed(batch_texts)

            # Map vectors to records
            for cid, vector, bid in zip(batch_ids, batch_vectors, batch_book_ids):
                meta = EmbeddingRecordMetadata(
                    model=model_name,
                    model_version="1.0.0",  # Placeholder for model version
                    dimension=dimension,
                    normalized=normalize_embeddings,
                    generated_at=generated_at,
                )
                record = EmbeddingRecord(
                    chunk_id=cid,
                    embedding=vector,
                    embedding_metadata=meta,
                    book_id=bid,
                )
                records.append(record)

        return records

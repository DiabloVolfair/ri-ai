"""Building and saving the local FAISS vector index from precomputed embeddings."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import faiss

from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH


class IndexBuilder:
    """Orchestrates FAISS vector index generation and mapping metadata storage."""

    def __init__(
        self,
        embeddings_path: str,
        index_path: str = DEFAULT_INDEX_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
    ):
        """Initializes the IndexBuilder.

        Args:
            embeddings_path: Path to the knowledge_embeddings.json source file.
            index_path: Target path for the FAISS binary index output.
            metadata_path: Target path for the mapping/metadata JSON output.
        """
        self.embeddings_path = Path(embeddings_path)
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)

    def build(self) -> Dict[str, Any]:
        """Loads precomputed embeddings, builds the FAISS index, and saves to disk.

        Returns:
            Dict[str, Any]: Metadata summarizing the execution metrics.
        """
        if not self.embeddings_path.exists():
            raise FileNotFoundError(f"Source embeddings file not found at {self.embeddings_path}")

        print(f"Loading precomputed embeddings from: {self.embeddings_path}")
        start_time = time.time()
        with open(self.embeddings_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        embedding_records = data.get("embeddings", [])
        total_embeddings = len(embedding_records)
        print(f"Loaded {total_embeddings} embedding records.")

        if total_embeddings == 0:
            raise ValueError("No embeddings found in the source file.")

        # Extract root metadata
        root_metadata = data.get("embedding_metadata", {})
        dimension = root_metadata.get("dimension")
        model_name = root_metadata.get("model")
        normalized = root_metadata.get("normalized", True)

        if not dimension:
            # Infer dimension from first record if missing from root metadata
            dimension = len(embedding_records[0]["embedding"])

        print(f"Embedding metadata: model={model_name}, dimension={dimension}, normalized={normalized}")

        # Extract vectors, chunk_ids, and book_ids
        vectors: List[List[float]] = []
        chunk_ids: List[str] = []
        book_ids: List[str] = []

        for record in embedding_records:
            vectors.append(record["embedding"])
            chunk_ids.append(record["chunk_id"])
            book_ids.append(record.get("book_id", "reverend_insanity"))

        # Convert to numpy array as expected by FAISS (float32)
        np_vectors = np.array(vectors, dtype=np.float32)
        
        # Verify shape
        if np_vectors.shape[1] != dimension:
            raise ValueError(
                f"Embedding vector dimension mismatch. Expected {dimension}, "
                f"but found {np_vectors.shape[1]} from data shape."
            )

        print(f"Building FAISS IndexFlatIP with dimension {dimension}...")
        # IndexFlatIP is exact search via Inner Product (equivalent to Cosine Similarity for normalized vectors)
        index = faiss.IndexFlatIP(dimension)
        index.add(np_vectors)

        # Write FAISS index to disk
        print(f"Saving binary FAISS index to: {self.index_path}")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))

        # Prepare and write mapping/metadata file
        print(f"Saving mapping metadata to: {self.metadata_path}")
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        metadata_content = {
            "index_type": "IndexFlatIP",
            "model_name": model_name,
            "dimension": dimension,
            "normalized": normalized,
            "total_vectors": total_embeddings,
            "mappings": [
                {"chunk_id": cid, "book_id": bid}
                for cid, bid in zip(chunk_ids, book_ids)
            ]
        }

        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata_content, f, indent=2, ensure_ascii=False)

        elapsed_time = time.time() - start_time
        print(f"FAISS index built and saved successfully in {elapsed_time:.2f} seconds.")

        return {
            "total_indexed": total_embeddings,
            "dimension": dimension,
            "model_name": model_name,
            "index_path": str(self.index_path),
            "metadata_path": str(self.metadata_path),
            "elapsed_seconds": elapsed_time,
        }


def build_bm25_index(chunks_path: str, output_path: str) -> int:
    """Builds the BM25 keyword index from knowledge chunks (embed_text, else content).

    Returns:
        int: Number of chunks indexed.
    """
    from backend.retrieval.bm25_index import BM25Index

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f).get("chunks", [])
    index = BM25Index.build(
        [c["chunk_id"] for c in chunks],
        [c.get("embed_text") or c["content"] for c in chunks],
    )
    index.save(output_path)
    return len(chunks)

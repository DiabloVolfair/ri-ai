"""Retrieval engine that searches the FAISS index and joins results with chunks."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import faiss

from backend.embeddings.provider import EmbeddingProvider
from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH, DEFAULT_K


class Retriever:
    """Retrieves top-K relevant text chunks using FAISS cosine similarity search."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        index_path: str = DEFAULT_INDEX_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
        chunks_path: Optional[str] = None,
    ):
        """Initializes the Retriever.

        Args:
            provider: Abstract EmbeddingProvider instance used to embed queries.
            index_path: Path to the FAISS binary index file.
            metadata_path: Path to the mapping/metadata JSON file.
            chunks_path: Path to the knowledge_chunks.json source file.
        """
        self.provider = provider
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)

        # Resolve project root relative to this file to locate default chunks path
        project_root = Path(__file__).resolve().parent.parent.parent
        self.chunks_path = Path(chunks_path) if chunks_path else project_root / "data" / "knowledge_chunks.json"

        # Lazy loaded components
        self.index: Optional[faiss.Index] = None
        self.mappings: Optional[List[Dict[str, str]]] = None
        self.chunks_map: Optional[Dict[str, Dict[str, Any]]] = None

    def load_index(self) -> None:
        """Loads the FAISS index, mapping metadata, and full chunk documents into memory."""
        if self.index is not None:
            return  # Already loaded

        # 1. Load FAISS binary index
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index file not found at {self.index_path}. Build it first.")
        
        print(f"Loading FAISS index from: {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))

        # 2. Load mapping metadata
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata mapping file not found at {self.metadata_path}. Build it first.")
        
        print(f"Loading mapping metadata from: {self.metadata_path}")
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.mappings = metadata.get("mappings", [])
        
        # Verify compatibility with EmbeddingProvider
        index_model = metadata.get("model_name")
        index_dim = metadata.get("dimension")
        provider_model = self.provider.get_model_name()
        provider_dim = self.provider.get_dimension()

        if index_dim != provider_dim:
            raise ValueError(
                f"Dimension mismatch: FAISS index dimension is {index_dim}, "
                f"but EmbeddingProvider dimension is {provider_dim}."
            )
        if index_model != provider_model:
            print(
                f"Warning: Embedding model mismatch. FAISS index model: '{index_model}', "
                f"Provider model: '{provider_model}'."
            )

        # 3. Load full text chunks for O(1) lookup
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"Knowledge chunks source file not found at {self.chunks_path}")

        print(f"Loading chunks for join from: {self.chunks_path}")
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)

        self.chunks_map = {
            chunk["chunk_id"]: chunk
            for chunk in chunks_data.get("chunks", [])
        }
        print("Index loading and chunk map construction completed.")

    def retrieve(self, query: str, top_k: int = DEFAULT_K) -> List[Dict[str, Any]]:
        """Retrieves top-K chunks most similar to the search query.

        Args:
            query: The natural language search query string.
            top_k: Number of most similar results to return.

        Returns:
            List[Dict[str, Any]]: List of top-K results, each formatted as:
                {
                    "chunk_id": str,
                    "score": float,
                    "content": str,
                    "metadata": dict
                }
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        # Ensure index and chunks are loaded
        self.load_index()

        # Check if mappings and chunks map are populated correctly
        if not self.mappings or not self.chunks_map:
            raise RuntimeError("Retriever failed to load mappings or chunk data correctly.")

        # Generate embedding vector for the search query
        query_vectors = self.provider.embed([query])
        if not query_vectors:
            raise ValueError("Failed to generate embedding for the search query.")
        
        query_vector = query_vectors[0]

        # Convert to numpy array shape (1, dimension) as float32
        np_query = np.array([query_vector], dtype=np.float32)

        # Query the FAISS index
        # index.search returns distances (inner products) and indexes
        distances, indices = self.index.search(np_query, top_k)

        results: List[Dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            # If FAISS returns -1, it means no match was found (e.g. index is smaller than top_k)
            if idx == -1 or idx >= len(self.mappings):
                continue

            mapping = self.mappings[idx]
            chunk_id = mapping["chunk_id"]

            # Retrieve chunk text and full metadata
            chunk_obj = self.chunks_map.get(chunk_id)
            if not chunk_obj:
                print(f"Warning: Chunk ID '{chunk_id}' found in FAISS metadata, but missing in knowledge_chunks.json.")
                continue

            results.append({
                "chunk_id": chunk_id,
                "score": float(dist),
                "content": chunk_obj.get("content", ""),
                "metadata": chunk_obj.get("metadata", {}),
            })

        return results

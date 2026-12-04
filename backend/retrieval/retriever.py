"""Retrieval engine that searches the FAISS index and joins results with chunks."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import faiss

from backend.embeddings.provider import EmbeddingProvider
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.config import (
    CANDIDATES_PER_SOURCE,
    DEFAULT_BM25_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_K,
    DEFAULT_METADATA_PATH,
    RERANK_CANDIDATES,
    RRF_K,
)
from backend.retrieval.fusion import rrf_fuse


class Retriever:
    """Retrieves top-K relevant text chunks using FAISS cosine similarity search."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        index_path: str = DEFAULT_INDEX_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
        chunks_path: Optional[str] = None,
        bm25_path: str = DEFAULT_BM25_PATH,
        reranker: Optional[Any] = None,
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
        self.bm25_path = Path(bm25_path)
        self.bm25: Optional[BM25Index] = None
        # Optional Reranker (backend.retrieval.reranker); None keeps the fused order
        self.reranker = reranker

    @classmethod
    def from_parts(
        cls,
        provider: EmbeddingProvider,
        index: faiss.Index,
        mappings: List[Dict[str, str]],
        chunks_map: Dict[str, Dict[str, Any]],
        bm25: Optional[BM25Index] = None,
    ) -> "Retriever":
        """Builds a ready retriever from in-memory parts (used by tests and tools)."""
        r = cls(provider)
        r.index, r.mappings, r.chunks_map, r.bm25 = index, mappings, chunks_map, bm25
        return r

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
        # 4. Load keyword index when present (older builds have none: vector-only search)
        if self.bm25_path.exists():
            print(f"Loading BM25 keyword index from: {self.bm25_path}")
            self.bm25 = BM25Index.load(str(self.bm25_path))
        else:
            print("No BM25 index found; using vector search only.")
        print("Index loading and chunk map construction completed.")

    def last_chapter(self) -> int:
        """Highest chapter_number in the loaded chunks (computed once)."""
        self.load_index()
        if getattr(self, "_last_chapter", None) is None:
            self._last_chapter = max(
                (c.get("chapter_number", 0) for c in self.chunks_map.values()), default=0
            )
        return self._last_chapter

    def candidates(self, query: str, max_chapter: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fused vector + keyword candidates, optionally limited to chapters <= max_chapter.

        Args:
            query: Natural language query.
            max_chapter: Highest chapter allowed (None = whole book).

        Returns:
            List[Dict[str, Any]]: Result dicts (chunk_id, score, content, embed_text,
                metadata incl. chapter_number), best first.
        """
        self.load_index()
        if not self.mappings or not self.chunks_map:
            raise RuntimeError("Retriever failed to load mappings or chunk data correctly.")

        def allowed(chunk_id: str) -> bool:
            chunk = self.chunks_map.get(chunk_id)
            if chunk is None:
                return False
            return max_chapter is None or chunk.get("chapter_number", 0) <= max_chapter

        # Vector candidates (whole index when filtering, so enough survive the filter)
        query_vector = self.provider.embed([query])[0]
        k = self.index.ntotal if max_chapter is not None else CANDIDATES_PER_SOURCE
        _, indices = self.index.search(np.array([query_vector], dtype=np.float32), k)
        vector_ids = [
            self.mappings[i]["chunk_id"] for i in indices[0] if 0 <= i < len(self.mappings)
        ]
        vector_ids = [cid for cid in vector_ids if allowed(cid)][:CANDIDATES_PER_SOURCE]

        rankings = [vector_ids]
        if self.bm25 is not None:
            scores = self.bm25.scores(query)
            order = np.argsort(-scores, kind="stable")
            keyword_ids = []
            for i in order:
                if not np.isfinite(scores[i]) or len(keyword_ids) >= CANDIDATES_PER_SOURCE:
                    break
                cid = self.bm25.chunk_ids[i]
                if allowed(cid):
                    keyword_ids.append(cid)
            rankings.append(keyword_ids)

        fused = rrf_fuse(rankings, k=RRF_K)
        weights = {cid: 0.0 for cid in fused}
        for ranking in rankings:
            for rank, cid in enumerate(ranking, start=1):
                weights[cid] += 1.0 / (RRF_K + rank)
        return [self._result(cid, weights[cid]) for cid in fused]

    def _result(self, chunk_id: str, score: float) -> Dict[str, Any]:
        """Result dict for a chunk; metadata gains chapter_number for callers."""
        chunk = self.chunks_map[chunk_id]
        metadata = dict(chunk.get("metadata", {}))
        metadata["chapter_number"] = chunk.get("chapter_number")
        return {
            "chunk_id": chunk_id,
            "score": float(score),
            "content": chunk.get("content", ""),
            "embed_text": chunk.get("embed_text") or chunk.get("content", ""),
            "metadata": metadata,
        }

    def retrieve(
        self, query: str, top_k: int = DEFAULT_K, max_chapter: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Top-k chunks for the query (hybrid search), optionally limited by chapter.

        Args:
            query: The natural language search query string.
            top_k: Number of results to return.
            max_chapter: Highest chapter allowed (None = whole book).

        Returns:
            List[Dict[str, Any]]: Up to top_k result dicts, best first.
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        candidates = self.candidates(query, max_chapter=max_chapter)
        if self.reranker is None:
            return candidates[:top_k]
        return self.reranker.rerank(query, candidates[:RERANK_CANDIDATES], top_n=top_k)

"""Configuration settings for the FAISS retrieval engine."""

from pathlib import Path

# Resolve paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Default storage locations
DEFAULT_INDEX_PATH = str(PROJECT_ROOT / "data" / "faiss_index.bin")
DEFAULT_METADATA_PATH = str(PROJECT_ROOT / "data" / "faiss_index_metadata.json")

# Default retrieval parameters
DEFAULT_K = 5

# Index Design Rationale:
# IndexFlatIP (Inner Product) is selected for exact cosine similarity search
# on L2-normalized embeddings. This is highly suitable and performant at the
# current scale (~9K vectors).
# If the codebase scales to multiple books (100K+ chunks), IndexFlatIP search
# speed may degrade. At that scale, consider switching to IndexIVFFlat (for
# inverted file IVF search) or IndexHNSWFlat (hierarchical navigable small world)
# to trade a small amount of accuracy for O(log N) approximate nearest neighbor (ANN) search.
# We keep IndexFlatIP as the default for now.
INDEX_TYPE = "IndexFlatIP"

# Hybrid search: candidates taken from each source (vector, BM25) before fusion
DEFAULT_BM25_PATH = str(PROJECT_ROOT / "data" / "bm25_index.pkl")
CANDIDATES_PER_SOURCE = 30
RRF_K = 60

# Cross-encoder used to re-rank fused candidates
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Only the best fused candidates are re-ranked (keeps CPU latency in budget)
RERANK_CANDIDATES = 30

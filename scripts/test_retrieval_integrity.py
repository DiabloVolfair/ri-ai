"""Integrity test for the Vector Index and Retrieval Engine."""

import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from backend.embeddings.config import (
    DEVICE,
    EMBEDDING_MODEL_NAME,
    MAX_SEQUENCE_LENGTH,
    NORMALIZE_EMBEDDINGS,
)
from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH
from backend.retrieval.retriever import Retriever


def test_retrieval_integrity() -> None:
    """Verifies retrieval system accuracy, self-consistency, and metadata schema properties."""
    print("=== Running Retrieval Integrity Tests ===")

    # 1. Initialize provider
    print("Initializing embedding provider...")
    provider = SentenceTransformerProvider(
        model_name=EMBEDDING_MODEL_NAME,
        device=DEVICE,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    # 2. Initialize Retriever
    retriever = Retriever(
        provider=provider,
        index_path=DEFAULT_INDEX_PATH,
        metadata_path=DEFAULT_METADATA_PATH,
    )
    
    # 3. Load Index
    print("Loading FAISS index...")
    retriever.load_index()

    # Check mapping alignment
    assert retriever.index is not None, "FAISS index should not be None after loading."
    assert retriever.mappings is not None, "Mappings should not be None after loading."
    assert retriever.chunks_map is not None, "Chunks map should not be None after loading."
    
    total_vectors = retriever.index.ntotal
    total_mappings = len(retriever.mappings)
    print(f"Total vectors in FAISS index: {total_vectors}")
    print(f"Total mappings loaded:        {total_mappings}")
    assert total_vectors == total_mappings, f"Vector count ({total_vectors}) does not match mappings count ({total_mappings})."
    assert total_vectors == 9259, f"Expected 9259 vectors, found {total_vectors}."

    # Verify that every mapping has 'chunk_id' and 'book_id'
    for mapping in retriever.mappings:
        assert "chunk_id" in mapping, "Mapping is missing chunk_id"
        assert "book_id" in mapping, "Mapping is missing book_id"
        assert mapping["book_id"] == "reverend_insanity", f"Expected book_id 'reverend_insanity', got {mapping['book_id']}"

    print("Metadata mappings and book_id fields validated successfully.")

    # 4. Exact match test
    # Let's retrieve a known chunk (e.g. 'RI-0001-005') and query its exact text.
    target_chunk_id = "RI-0001-005"
    target_chunk = retriever.chunks_map.get(target_chunk_id)
    assert target_chunk is not None, f"Target chunk '{target_chunk_id}' not found in chunks map."
    
    query_text = target_chunk["content"]
    print(f"\nPerforming exact-match query for chunk: {target_chunk_id}")
    
    results = retriever.retrieve(query_text, top_k=5)
    assert len(results) > 0, "Retrieve returned no results for the exact-match query."
    
    top_result = results[0]
    print(f"Top match chunk ID: {top_result['chunk_id']}")
    print(f"Top match similarity score: {top_result['score']:.6f}")
    
    assert top_result["chunk_id"] == target_chunk_id, f"Expected top match to be {target_chunk_id}, but got {top_result['chunk_id']}"
    # Since query is identical to document, and vector is normalized, score (inner product) should be close to 1.0
    assert abs(top_result["score"] - 1.0) < 1e-3, f"Similarity score {top_result['score']} is not close to 1.0."

    # Validate output schema of retrieved objects
    for res in results:
        assert "chunk_id" in res, "Result dict missing 'chunk_id'"
        assert "score" in res, "Result dict missing 'score'"
        assert "content" in res, "Result dict missing 'content'"
        assert "metadata" in res, "Result dict missing 'metadata'"
        
        meta = res["metadata"]
        assert "book_id" in meta, "Chunk metadata missing 'book_id'"
        assert meta["book_id"] == "reverend_insanity", f"Expected book_id 'reverend_insanity' in chunk metadata, got {meta['book_id']}"
        assert "chapter_title" in meta, "Chunk metadata missing 'chapter_title'"

    print("Exact match test passed successfully!")

    # 5. General text search test
    general_query = "Spring Autumn Cicada rebirth demon sect"
    print(f"\nPerforming general query: '{general_query}'")
    results = retriever.retrieve(general_query, top_k=3)
    assert len(results) == 3, f"Expected 3 results, got {len(results)}"
    
    print("Top matches:")
    for rank, res in enumerate(results, 1):
        print(f"  {rank}. [{res['chunk_id']}] score={res['score']:.4f} | chapter='{res['metadata']['chapter_title']}'")
        print(f"     Preview: {res['content'].replace('\n', ' ')[:100]}...")

    print("\nAll integrity checks PASSED successfully!")


if __name__ == "__main__":
    try:
        test_retrieval_integrity()
    except AssertionError as ae:
        print(f"\n[FAIL] Integrity assertion failed: {ae}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

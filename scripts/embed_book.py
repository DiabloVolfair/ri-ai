"""Script to generate vector embeddings for all knowledge chunks."""

import datetime
import json
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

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
from backend.embeddings.models import EmbeddingsResult, RootEmbeddingMetadata
from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
from backend.embeddings.validators import validate_embeddings


def main() -> None:
    """Main function orchestrating loading, embedding, validating and saving chunks."""
    print("=== Embedding Generation Pipeline ===")

    # Resolve paths
    project_root = Path(__file__).resolve().parent.parent
    chunks_path = project_root / "data" / "knowledge_chunks.json"
    output_path = project_root / "data" / "knowledge_embeddings.json"

    if not chunks_path.exists():
        print(f"Error: Source chunk file not found at {chunks_path}")
        sys.exit(1)

    print(f"Loading chunks from: {chunks_path}")
    with open(chunks_path, "r", encoding="utf-8") as f:
        source_data = json.load(f)

    chunks = source_data.get("chunks", [])
    total_chunks = len(chunks)
    print(f"Loaded {total_chunks} chunks.")

    if total_chunks == 0:
        print("Error: No chunks found in source file.")
        sys.exit(1)

    # Initialize Provider
    print(f"Initializing embedding provider: {EMBEDDING_PROVIDER}")
    print(f"Model Name: {EMBEDDING_MODEL_NAME}")
    print(f"Device: {DEVICE}")

    try:
        provider = SentenceTransformerProvider(
            model_name=EMBEDDING_MODEL_NAME,
            device=DEVICE,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )
    except Exception as e:
        print(f"Failed to initialize SentenceTransformerProvider: {e}")
        sys.exit(1)

    actual_device = provider.device
    actual_dimension = provider.get_dimension()
    print(f"Provider initialized. Device used: {actual_device}, Dimension: {actual_dimension}")

    if "--check-tokens" in sys.argv:
        tokenizer = provider.model.tokenizer
        texts = [c.get("embed_text") or c["content"] for c in chunks]
        lengths = [len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
        over = sum(1 for n in lengths if n > MAX_SEQUENCE_LENGTH)
        print(f"Token check: {over} of {len(texts)} texts exceed {MAX_SEQUENCE_LENGTH} tokens "
              f"(max {max(lengths)}).")
        sys.exit(1 if over else 0)

    # Initialize Engine
    engine = EmbeddingEngine(provider=provider, batch_size=BATCH_SIZE)

    # Generate Embeddings
    print(f"Generating embeddings using batch size {BATCH_SIZE}...")
    start_time = time.time()
    try:
        records = engine.generate_embeddings(
            chunks=chunks,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )
    except Exception as e:
        print(f"Failed during embedding generation: {e}")
        sys.exit(1)
    end_time = time.time()

    elapsed_time = end_time - start_time
    embeddings_per_sec = total_chunks / elapsed_time if elapsed_time > 0 else 0.0

    print("Embedding generation completed. Running validation checks...")

    # Run Validation
    chunk_ids = [c["chunk_id"] for c in chunks]
    is_valid, validation_errors = validate_embeddings(
        embeddings=records,
        chunk_ids=chunk_ids,
        expected_dimension=actual_dimension,
        check_normalized=NORMALIZE_EMBEDDINGS,
    )

    validation_status = "PASS" if is_valid else "FAIL"
    if not is_valid:
        print("Validation errors detected:")
        for err in validation_errors[:10]:
            print(f" - {err}")
        if len(validation_errors) > 10:
            print(f" ... and {len(validation_errors) - 10} more errors.")
    else:
        print("Validation checks passed successfully.")

    # Prepare Output
    processing_history = source_data.get("processing_history", [])
    updated_history = list(processing_history)
    updated_history.append(
        {
            "stage": "knowledge_embeddings",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
            "version": "1.0.0",
            "input_file": "knowledge_chunks.json",
        }
    )

    global_metadata = RootEmbeddingMetadata(
        model=EMBEDDING_MODEL_NAME,
        provider=EMBEDDING_PROVIDER,
        dimension=actual_dimension,
        normalized=NORMALIZE_EMBEDDINGS,
        total_embeddings=total_chunks,
        generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
    )

    result = EmbeddingsResult(
        schema_version="1.0.0",
        embedding_metadata=global_metadata,
        processing_history=updated_history,
        embeddings=records,
    )

    # Save to disk
    print(f"Saving embeddings result to: {output_path}")
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 40)
    print("=== PIPELINE COMPLETION REPORT ===")
    print("=" * 40)
    print(f"Model Name:         {EMBEDDING_MODEL_NAME}")
    print(f"Provider:           {EMBEDDING_PROVIDER}")
    print(f"Dimension:          {actual_dimension}")
    print(f"Device:             {actual_device}")
    print(f"Batch Size:         {BATCH_SIZE}")
    print(f"Chunks Processed:   {total_chunks}")
    print(f"Time Taken:         {elapsed_time:.2f} seconds")
    print(f"Embeddings/Sec:     {embeddings_per_sec:.2f}")
    print(f"Validation Status:  {validation_status}")
    print("=" * 40)

    if not is_valid:
        sys.exit(1)


if __name__ == "__main__":
    main()

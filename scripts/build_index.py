"""CLI script to build and serialize the FAISS index from knowledge embeddings."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH
from backend.retrieval.index_builder import IndexBuilder


def main() -> None:
    """CLI Entry point for building the FAISS index."""
    parser = argparse.ArgumentParser(
        description="Build and save local FAISS index from precomputed embeddings."
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=str(project_root / "data" / "knowledge_embeddings.json"),
        help="Path to the source knowledge_embeddings.json file.",
    )
    parser.add_argument(
        "--index",
        type=str,
        default=DEFAULT_INDEX_PATH,
        help="Path to save the generated binary FAISS index.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=DEFAULT_METADATA_PATH,
        help="Path to save the index mapping metadata JSON file.",
    )

    args = parser.parse_args()

    print("=== FAISS Index Building Pipeline ===")
    print(f"Embeddings Source: {args.embeddings}")
    print(f"Target Index Path: {args.index}")
    print(f"Target Metadata:   {args.metadata}")
    print("=====================================")

    try:
        builder = IndexBuilder(
            embeddings_path=args.embeddings,
            index_path=args.index,
            metadata_path=args.metadata,
        )
        stats = builder.build()
        
        print("\n=== BUILD SUCCESS REPORT ===")
        print(f"Total Chunks Indexed:  {stats['total_indexed']}")
        print(f"Vector Dimensions:     {stats['dimension']}")
        print(f"Embedding Model:       {stats['model_name']}")
        print(f"Time Taken:            {stats['elapsed_seconds']:.3f} seconds")
        print("============================\n")
        
    except Exception as e:
        print(f"Error occurred during index building: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

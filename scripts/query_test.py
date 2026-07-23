"""CLI script to test retrieval from the FAISS index with a sample query."""

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from rich.console import Console
from rich.table import Table

from backend.embeddings.config import (
    DEVICE,
    EMBEDDING_MODEL_NAME,
    MAX_SEQUENCE_LENGTH,
    NORMALIZE_EMBEDDINGS,
)
from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH, DEFAULT_K
from backend.retrieval.retriever import Retriever


def main() -> None:
    """CLI Entry point for testing retrieval."""
    parser = argparse.ArgumentParser(
        description="Query the local FAISS index and retrieve relevant book chunks."
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="The search query. If empty, the script will prompt for input.",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=DEFAULT_K,
        help=f"Number of top matching chunks to retrieve (default: {DEFAULT_K}).",
    )
    parser.add_argument(
        "--index",
        type=str,
        default=DEFAULT_INDEX_PATH,
        help="Path to the binary FAISS index file.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=DEFAULT_METADATA_PATH,
        help="Path to the index metadata/mapping JSON file.",
    )

    args = parser.parse_args()
    console = Console()

    # Prompt interactively if query is not provided
    query_str = args.query.strip()
    if not query_str:
        try:
            query_str = console.input("[bold cyan]Enter search query:[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Query test cancelled.[/]")
            sys.exit(0)

    if not query_str:
        console.print("[red]Error: Query string cannot be empty.[/]")
        sys.exit(1)

    console.print(f"\n[bold green]=== FAISS Retrieval Test ===[/]")
    console.print(f"Query: [yellow]'{query_str}'[/]")
    console.print(f"Top-K: [yellow]{args.k}[/]\n")

    # 1. Initialize the Embedding Provider
    console.print("[dim]Initializing SentenceTransformer provider...[/]")
    try:
        provider = SentenceTransformerProvider(
            model_name=EMBEDDING_MODEL_NAME,
            device=DEVICE,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )
    except Exception as e:
        console.print(f"[bold red]Failed to initialize EmbeddingProvider: {e}[/]")
        sys.exit(1)

    # 2. Initialize Retriever
    retriever = Retriever(
        provider=provider,
        index_path=args.index,
        metadata_path=args.metadata,
    )

    # 3. Perform Retrieval and time it
    console.print("[dim]Loading index and executing search...[/]")
    start_time = time.time()
    try:
        results = retriever.retrieve(query_str, top_k=args.k)
        search_time = time.time() - start_time
    except Exception as e:
        console.print(f"[bold red]Search failed: {e}[/]")
        sys.exit(1)

    console.print(f"Search completed in [green]{search_time:.4f}[/] seconds.\n")

    if not results:
        console.print("[yellow]No matches found.[/]")
        sys.exit(0)

    # 4. Display Results in a Rich Table
    table = Table(title=f"Top {len(results)} Search Results for: '{query_str}'", show_lines=True)
    table.add_column("Rank", justify="center", style="bold cyan", width=6)
    table.add_column("Score", justify="right", style="green", width=10)
    table.add_column("Chunk ID", style="magenta", width=12)
    table.add_column("Chapter", style="blue", width=30)
    table.add_column("Text Preview", style="white")

    for rank, res in enumerate(results, 1):
        score = f"{res['score']:.4f}"
        chunk_id = res["chunk_id"]
        
        # Extract chapter title or number
        metadata = res.get("metadata", {})
        chapter_title = metadata.get("chapter_title", f"Chapter {res.get('chapter_number', 'Unknown')}")
        book_id = metadata.get("book_id", "unknown")
        chapter_display = f"{chapter_title} ({book_id})"

        # Create text preview (replace newlines with spaces for clean tabular formatting)
        content_clean = res.get("content", "").replace("\n", " ").strip()
        if len(content_clean) > 150:
            preview = content_clean[:147] + "..."
        else:
            preview = content_clean

        table.add_row(str(rank), score, chunk_id, chapter_display, preview)

    console.print(table)


if __name__ == "__main__":
    main()

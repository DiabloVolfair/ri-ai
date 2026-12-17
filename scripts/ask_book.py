"""CLI script to query the book using local FAISS retrieval and the Groq API."""

import argparse
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Import embeddings provider configuration and implementation
from backend.embeddings.config import (
    DEVICE,
    EMBEDDING_MODEL_NAME,
    MAX_SEQUENCE_LENGTH,
    NORMALIZE_EMBEDDINGS,
)
from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider

# Import retrieval engine
from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH
from backend.retrieval.retriever import Retriever

# Import RAG Answer Generation components
from backend.generation.config import GROQ_MODEL_NAME, DEFAULT_K_CHUNKS
from backend.generation.providers import make_llm, provider_name
from backend.generation.rag_engine import RAGEngine


def main() -> None:
    """CLI Entry point for answering questions using the RAG pipeline."""
    # Load environment variables from .env file
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Ask questions about the book and receive context-grounded answers."
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default="",
        help="The question to ask. If empty, the script prompts for input.",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=DEFAULT_K_CHUNKS,
        help=f"Number of retrieved context chunks to feed the LLM (default: {DEFAULT_K_CHUNKS}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=GROQ_MODEL_NAME,
        help=f"LLM model name override (default: {GROQ_MODEL_NAME}).",
    )

    args = parser.parse_args()
    console = Console()

    # Prompt interactively if question is empty
    question_str = args.question.strip()
    if not question_str:
        try:
            question_str = console.input("[bold cyan]Ask a question about the book:[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Query cancelled.[/]")
            sys.exit(0)

    if not question_str:
        console.print("[red]Error: Question string cannot be empty.[/]")
        sys.exit(1)

    console.print(f"\n[bold green]=== Grounded RAG Query ===[/]")
    console.print(f"Question: [yellow]'{question_str}'[/]")
    console.print(f"Retrieving Top-K Contexts: [yellow]{args.k}[/]\n")

    # 1. Initialize Retriever
    console.print("[dim]Initializing embedding provider & retriever...[/]")
    try:
        embed_provider = SentenceTransformerProvider(
            model_name=EMBEDDING_MODEL_NAME,
            device=DEVICE,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )
        retriever = Retriever(
            provider=embed_provider,
            index_path=DEFAULT_INDEX_PATH,
            metadata_path=DEFAULT_METADATA_PATH,
        )
    except Exception as e:
        console.print(f"[bold red]Failed to initialize retrieval components: {e}[/]")
        sys.exit(1)

    # 2. Initialize LLM Provider (host chosen by LLM_PROVIDER)
    console.print(f"[dim]Initializing {provider_name()} client (using model: {args.model})...[/]")
    try:
        llm_provider = make_llm(args.model)
    except Exception as e:
        console.print(f"[bold red]Configuration error: {e}[/]")
        console.print("[yellow]Hint: Check LLM_PROVIDER and its API key in your .env file.[/]")
        sys.exit(1)

    # 3. Instantiate RAG Orchestrator
    rag_engine = RAGEngine(retriever=retriever, llm_provider=llm_provider)

    # 4. Generate grounded answer
    console.print("[dim]Querying FAISS and generating answer...[/]")
    start_time = time.time()
    try:
        results = rag_engine.answer_question(question_str, top_k=args.k)
        execution_time = time.time() - start_time
    except Exception as e:
        console.print(f"[bold red]RAG Execution failed: {e}[/]")
        sys.exit(1)

    console.print(f"Answer generated in [green]{execution_time:.3f}[/] seconds.\n")

    # 5. Render Answer and Sources
    answer_text = results["answer"]
    retrieved_chunks = results["retrieved_chunks"]

    # Render answer in a beautiful Panel box
    console.print(Panel(
        answer_text,
        title="[bold green]Grounded Answer[/]",
        border_style="green",
        padding=(1, 2)
    ))

    console.print("\n[bold magenta]=== Context Sources Passed to LLM ===[/]")
    
    if not retrieved_chunks:
        console.print("[yellow]No source chunks were retrieved for context.[/]")
    else:
        table = Table(show_header=True, header_style="bold blue")
        table.add_column("Source ID", style="cyan", width=12)
        table.add_column("Chapter", style="white")
        table.add_column("Book ID", style="dim white", width=18)
        table.add_column("Sim Score", style="green", justify="right", width=10)

        for chunk in retrieved_chunks:
            chunk_id = chunk.get("chunk_id", "Unknown")
            metadata = chunk.get("metadata", {})
            chapter_title = metadata.get("chapter_title", "Unknown Chapter")
            book_id = metadata.get("book_id", "reverend_insanity")
            score = f"{chunk.get('score', 0.0):.4f}"
            
            table.add_row(chunk_id, chapter_title, book_id, score)

        console.print(table)
    console.print()


if __name__ == "__main__":
    main()

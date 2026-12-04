"""FastAPI server application and lifecycle configuration."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Import route definitions
from backend.api.routes import router


def build_rag_engine(
    api_key: Optional[str] = None,
    with_llm: bool = True,
    with_reranker: bool = True,
    with_cache: bool = True,
    with_planner: bool = True,
    data_dir: Optional[str] = None,
):
    """Builds the RAG pipeline used by the API and the evaluation script.

    Args:
        api_key: Groq key override (defaults to GROQ_API_KEY).
        with_llm: False builds retrieval only (no Groq key needed).
        with_reranker: False skips the cross-encoder (fused order is kept).
        with_cache: False disables the answer cache (evaluation runs).
        with_planner: False answers every question by the simple path.
        data_dir: Load index/chunks from this folder instead of data/ (e.g. data/baseline).
    """
    from backend.embeddings.config import (
        DEVICE,
        EMBEDDING_MODEL_NAME,
        MAX_SEQUENCE_LENGTH,
        NORMALIZE_EMBEDDINGS,
    )
    from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
    from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH
    from backend.retrieval.retriever import Retriever
    from backend.generation.config import FALLBACK_MODEL_NAME, GROQ_MODEL_NAME
    from backend.generation.groq_provider import GroqProvider
    from backend.generation.rag_engine import RAGEngine

    embed_provider = SentenceTransformerProvider(
        model_name=EMBEDDING_MODEL_NAME,
        device=DEVICE,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )
    reranker = None
    if with_reranker:
        from backend.retrieval.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker(device=DEVICE)
    paths = {"index_path": DEFAULT_INDEX_PATH, "metadata_path": DEFAULT_METADATA_PATH}
    if data_dir:
        from pathlib import Path

        d = Path(data_dir)
        paths = {
            "index_path": str(d / "faiss_index.bin"),
            "metadata_path": str(d / "faiss_index_metadata.json"),
            "chunks_path": str(d / "knowledge_chunks.json"),
            "bm25_path": str(d / "bm25_index.pkl"),
        }
    retriever = Retriever(provider=embed_provider, reranker=reranker, **paths)
    retriever.load_index()

    llm_provider = GroqProvider(model_name=GROQ_MODEL_NAME, api_key=api_key) if with_llm else None
    fallback_llm = (
        GroqProvider(model_name=FALLBACK_MODEL_NAME, api_key=api_key) if with_llm else None
    )
    cache = None
    if with_cache and with_llm:
        from backend.generation.answer_cache import AnswerCache
        cache = AnswerCache()
    planner = None
    if with_planner and with_llm:
        from backend.generation.planner import QueryPlanner
        planner = QueryPlanner(
            GroqProvider(model_name=FALLBACK_MODEL_NAME, api_key=api_key, max_tokens=600)
        )
    return RAGEngine(
        retriever=retriever,
        llm_provider=llm_provider,
        cache=cache,
        fallback_llm=fallback_llm,
        planner=planner,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages the server application lifespan: loads models once at startup."""
    # 1. Load environment variables from local .env
    load_dotenv()

    print("=== API Server Startup: Initializing RAG Pipeline ===")
    try:
        app.state.rag_engine = build_rag_engine()
        print("=== RAG Pipeline Successfully Loaded and Operational ===")
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to load RAG pipeline components: {e}")
        raise e

    yield
    
    print("=== API Server Shutdown: Cleaning Lifespan State ===")


# Create FastAPI application instance
app = FastAPI(
    title="RI-AI Web API",
    description="REST API service to query context-grounded Q&A over the web novel 'Reverend Insanity'.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS (Permissive for local development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach routes
app.include_router(router)

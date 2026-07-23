"""FastAPI server application and lifecycle configuration."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Import route definitions
from backend.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages the server application lifespan: loads models once at startup."""
    # 1. Load environment variables from local .env
    load_dotenv()

    # 2. Eagerly initialize shared RAG engine components
    from backend.embeddings.config import (
        DEVICE,
        EMBEDDING_MODEL_NAME,
        MAX_SEQUENCE_LENGTH,
        NORMALIZE_EMBEDDINGS,
    )
    from backend.embeddings.sentence_transformer_provider import SentenceTransformerProvider
    from backend.retrieval.config import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH
    from backend.retrieval.retriever import Retriever
    from backend.generation.config import GROQ_MODEL_NAME
    from backend.generation.groq_provider import GroqProvider
    from backend.generation.rag_engine import RAGEngine

    print("=== API Server Startup: Initializing RAG Pipeline ===")
    
    try:
        # Initialize Embedding Provider
        print("[Lifespan] Initializing SentenceTransformer Provider...")
        embed_provider = SentenceTransformerProvider(
            model_name=EMBEDDING_MODEL_NAME,
            device=DEVICE,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )

        # Initialize Retriever and load FAISS index
        print("[Lifespan] Initializing FAISS Retriever...")
        retriever = Retriever(
            provider=embed_provider,
            index_path=DEFAULT_INDEX_PATH,
            metadata_path=DEFAULT_METADATA_PATH,
        )
        retriever.load_index()

        # Initialize Groq Cloud LLM Provider
        print(f"[Lifespan] Initializing Groq Provider (model: {GROQ_MODEL_NAME})...")
        llm_provider = GroqProvider(model_name=GROQ_MODEL_NAME)

        # Instantiate Orchestrator
        print("[Lifespan] Creating RAGEngine orchestrator...")
        rag_engine = RAGEngine(retriever=retriever, llm_provider=llm_provider)

        # Store engine in application state (available to all route handlers)
        app.state.rag_engine = rag_engine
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

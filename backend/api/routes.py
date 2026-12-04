"""FastAPI route handlers for health checks and Q&A endpoints."""

from fastapi import APIRouter, HTTPException, Request

from backend.api.schemas import AskRequest, AskResponse, BookInfo, SourceItem
from backend.generation.rag_engine import ServiceBusyError

BUSY_MESSAGE = "LoreForge is busy right now. Please try again in a minute."

router = APIRouter()


@router.get("/health")
def health_check() -> dict:
    """Simple API health check endpoint.

    Returns:
        dict: Server status indicating operational status.
    """
    return {"status": "ok"}


@router.get("/book", response_model=BookInfo)
def book_info(request: Request) -> BookInfo:
    """Title and last indexed chapter (the UI validates reading positions against it)."""
    rag_engine = getattr(request.app.state, "rag_engine", None)
    if not rag_engine:
        raise HTTPException(status_code=500, detail="RAGEngine is not initialized.")
    return BookInfo(title="Reverend Insanity", last_chapter=rag_engine.retriever.last_chapter())


@router.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest, request: Request) -> AskResponse:
    """Endpoint to submit questions to the context-grounded RAG Answer Generation Engine.

    Args:
        req: Validated AskRequest containing query question and top_k context limit.
        request: Starlette Request object accessing global application state.

    Returns:
        AskResponse: Validated response schema with natural language answer and source citations.
    """
    # Retrieve RAGEngine instance initialized during app startup lifespan
    rag_engine = getattr(request.app.state, "rag_engine", None)
    if not rag_engine:
        raise HTTPException(
            status_code=500,
            detail="RAGEngine is not initialized in the application state."
        )

    try:
        # Run Q&A pipeline
        results = rag_engine.answer_question(
            req.question, top_k=req.top_k, max_chapter=req.max_chapter
        )
        
        # Compile source citations
        sources = []
        for chunk in results.get("retrieved_chunks", []):
            chunk_id = chunk.get("chunk_id", "Unknown")
            score = float(chunk.get("score", 0.0))
            
            # Resolve chapter title
            metadata = chunk.get("metadata", {})
            chapter = metadata.get("chapter_title", f"Chapter {chunk.get('chapter_number', 'Unknown')}")
            
            sources.append(
                SourceItem(
                    chunk_id=chunk_id,
                    chapter=chapter,
                    score=score,
                    content=chunk.get("content", "")
                )
            )

        return AskResponse(
            answer=results.get("answer", "I could not find this in the book"),
            sources=sources,
            degraded=bool(results.get("degraded", False)),
            limited_to=results.get("limited_to"),
        )

    except ServiceBusyError:
        raise HTTPException(status_code=503, detail=BUSY_MESSAGE)
    except Exception as e:
        # HTTP 500 with detailed error message
        raise HTTPException(
            status_code=500,
            detail=f"Error occurred during RAG pipeline execution: {str(e)}"
        )

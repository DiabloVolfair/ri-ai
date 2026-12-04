"""Pydantic data models for request and response validation."""

from typing import List, Optional
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Request model for Q&A query endpoints."""

    question: str = Field(
        ...,
        min_length=1,
        description="The natural language question to ask the RAG assistant.",
        examples=["What is the Spring Autumn Cicada?"],
    )
    top_k: Optional[int] = Field(
        8,
        ge=1,
        le=20,
        description="Number of context document chunks to retrieve.",
        examples=[8],
    )
    max_chapter: Optional[int] = Field(
        None,
        ge=1,
        strict=True,
        description="Spoiler-free mode: only use chapters 1..max_chapter (omit for whole book).",
        examples=[412],
    )


class SourceItem(BaseModel):
    """Grounded context metadata source item representation."""

    chunk_id: str = Field(..., description="Unique chunk identifier.")
    chapter: str = Field(..., description="Chapter title or coordinate.")
    score: float = Field(..., description="Similarity confidence score.")
    content: str = Field(..., description="The raw context text content of the chunk.")


class AskResponse(BaseModel):
    """Response model returning RAG answer and list of citations sources."""

    answer: str = Field(..., description="Context-grounded natural-language generated answer.")
    sources: List[SourceItem] = Field(..., description="List of source context documents cited.")
    degraded: bool = Field(
        False, description="True when a smaller fallback model answered (primary rate limited)."
    )
    limited_to: Optional[int] = Field(
        None, description="Chapter limit applied to this answer, or null for the whole book."
    )


class BookInfo(BaseModel):
    """Basic facts about the indexed book."""

    title: str
    last_chapter: int

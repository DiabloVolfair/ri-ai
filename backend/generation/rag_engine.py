"""Orchestrator linking retrieval and text generation into an end-to-end RAG pipeline."""

from typing import Any, Dict, Optional

from backend.generation.answer_cache import AnswerCache
from backend.generation.config import DEFAULT_K_CHUNKS
from backend.generation.llm_provider import LLMProvider
from backend.generation.prompt_builder import PromptBuilder


class RAGEngine:
    """Retrieves passages, builds the grounded prompt and asks the LLM, with caching."""

    def __init__(
        self,
        retriever: Any,
        llm_provider: Optional[LLMProvider],
        cache: Optional[AnswerCache] = None,
    ):
        """Initializes the RAGEngine orchestrator.

        Args:
            retriever: Retriever exposing retrieve(query, top_k, max_chapter).
            llm_provider: Provider for the final answer (None = retrieval-only use).
            cache: Optional answer cache.
        """
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.cache = cache
        self.prompt_builder = PromptBuilder()

    def answer_question(
        self, question: str, top_k: int = DEFAULT_K_CHUNKS, max_chapter: Optional[int] = None
    ) -> Dict[str, Any]:
        """Answers a question from the book.

        Args:
            question: Natural language question.
            top_k: Number of passages given to the LLM.
            max_chapter: Highest chapter the answer may use (None = whole book).

        Returns:
            Dict[str, Any]: question, answer, retrieved_chunks, degraded, cached.
        """
        if self.cache is not None:
            hit = self.cache.get(question, max_chapter, top_k)
            if hit is not None:
                return dict(hit, cached=True)

        chunks = self.retriever.retrieve(question, top_k=top_k, max_chapter=max_chapter)
        prompt = self.prompt_builder.build(chunks, question)
        answer = self.llm_provider.generate(prompt)

        result = {
            "question": question,
            "answer": answer,
            "retrieved_chunks": chunks,
            "degraded": False,
            "cached": False,
        }
        if self.cache is not None and not result["degraded"]:
            self.cache.put(question, max_chapter, top_k, result)
        return result

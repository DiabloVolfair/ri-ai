"""Orchestrator linking retrieval and text generation into an end-to-end RAG pipeline."""

import time
from typing import Any, Dict, List, Optional, Tuple

from backend.generation.answer_cache import AnswerCache
from backend.generation.config import DEFAULT_K_CHUNKS
from backend.generation.llm_provider import LLMProvider, RateLimitedError
from backend.generation.prompt_builder import PromptBuilder


class ServiceBusyError(Exception):
    """Every configured LLM is rate limited; the caller should ask the user to retry."""


class RAGEngine:
    """Retrieves passages, builds the grounded prompt and asks the LLM, with caching."""

    def __init__(
        self,
        retriever: Any,
        llm_provider: Optional[LLMProvider],
        cache: Optional[AnswerCache] = None,
        fallback_llm: Optional[LLMProvider] = None,
        retry_delay_s: float = 2.0,
        planner: Optional[Any] = None,
    ):
        """Initializes the RAGEngine orchestrator.

        Args:
            retriever: Retriever exposing retrieve(query, top_k, max_chapter).
            llm_provider: Provider for the final answer (None = retrieval-only use).
            cache: Optional answer cache.
            fallback_llm: Smaller model used when the primary stays rate limited.
            retry_delay_s: Wait before the single retry of the primary.
            planner: Optional QueryPlanner splitting broad questions into sub-queries.
        """
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.cache = cache
        self.fallback_llm = fallback_llm
        self.retry_delay_s = retry_delay_s
        self.planner = planner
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
            Dict[str, Any]: question, answer, retrieved_chunks, degraded, cached, usage,
                subqueries.

        Raises:
            ServiceBusyError: When the primary (after one retry) and fallback are limited.
        """
        # A reader-set limit always keeps the spoiler-safe prompt, even at or past the last
        # indexed chapter: the index can end before the novel does, and the model may know
        # the rest. (Retrieval treats a limit past the index as "everything indexed".)
        if self.cache is not None:
            hit = self.cache.get(question, max_chapter, top_k)
            if hit is not None:
                return dict(hit, cached=True)

        subqueries: List[str] = self.planner.plan(question) if self.planner else []
        plan_usage = [getattr(self.planner, "last_usage", None)] if self.planner else []

        if subqueries:
            chunks = self._retrieve_broad(question, subqueries, top_k, max_chapter)
        else:
            chunks = self.retriever.retrieve(question, top_k=top_k, max_chapter=max_chapter)
        prompt = self.prompt_builder.build(chunks, question, max_chapter=max_chapter)
        answer, degraded, usage = self._generate(prompt)
        # gpt-oss sometimes cites with full-width brackets; keep the [RI-....] format
        answer = answer.replace("\u3010", "[").replace("\u3011", "]")
        usage = [u for u in plan_usage + usage if u]

        result = {
            "question": question,
            "answer": answer,
            "retrieved_chunks": chunks,
            "degraded": degraded,
            "cached": False,
            "usage": usage,
            "subqueries": subqueries,
            "limited_to": max_chapter,
        }
        if degraded:
            result["fallback_reason"] = self._fallback_reason
        if self.cache is not None and not result["degraded"]:
            self.cache.put(question, max_chapter, top_k, result)
        return result

    def _generate(self, prompt: str) -> Tuple[str, bool, List[Dict[str, Any]]]:
        """Primary model, one retry on rate limit, then the fallback model (degraded)."""
        self._fallback_reason = None
        for attempt in range(2):
            try:
                answer = self.llm_provider.generate(prompt)
                return answer, False, [getattr(self.llm_provider, "last_usage", None)]
            except RateLimitedError as e:
                self._fallback_reason = f"{type(e).__name__}: {str(e)[:300]}"
                if attempt == 0:
                    time.sleep(self.retry_delay_s)

        if self.fallback_llm is not None:
            try:
                answer = self.fallback_llm.generate(prompt)
                return answer, True, [getattr(self.fallback_llm, "last_usage", None)]
            except RateLimitedError:
                pass
        raise ServiceBusyError("All language models are rate limited.")

    def _retrieve_broad(
        self, question: str, subqueries: List[str], top_k: int, max_chapter: Optional[int]
    ) -> List[Dict[str, Any]]:
        """Best passages per query (question + sub-queries), interleaved and de-duplicated.

        Each list is re-ranked against its own query so every part of the story the planner
        named keeps a share of the final passages.
        """
        limit = min(top_k + 2, 10)
        queries = [question] + subqueries
        per_query = -(-limit // len(queries)) + 1  # ceil + 1 spare for duplicates
        reranker = getattr(self.retriever, "reranker", None)

        lists = []
        for q in queries:
            cands = self.retriever.candidates(q, max_chapter=max_chapter)
            if reranker is not None:
                # Cap what each query sends to the CPU cross-encoder
                cands = reranker.rerank(q, cands[: per_query * 4], top_n=per_query)
            lists.append(cands[:per_query])

        merged: List[Dict[str, Any]] = []
        seen = set()
        for rank in range(per_query):
            for cands in lists:
                if rank < len(cands) and cands[rank]["chunk_id"] not in seen:
                    seen.add(cands[rank]["chunk_id"])
                    merged.append(cands[rank])
        return merged[:limit]

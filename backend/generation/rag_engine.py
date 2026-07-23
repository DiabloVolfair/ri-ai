"""Orchestrator linking retrieval and text generation into an end-to-end RAG pipeline."""

from typing import Any, Dict

from backend.generation.llm_provider import LLMProvider
from backend.generation.prompt_builder import PromptBuilder
from backend.retrieval.retriever import Retriever


class RAGEngine:
    """Orchestrates query retrieval, prompt compiling, and model text generation."""

    def __init__(self, retriever: Retriever, llm_provider: LLMProvider):
        """Initializes the RAGEngine orchestrator.

        Args:
            retriever: Configured Retriever instance to query the FAISS index.
            llm_provider: LLM provider wrapper instance to execute inferences.
        """
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.prompt_builder = PromptBuilder()

    def answer_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Runs the grounded query pipeline: retrieves chunks, prompts the LLM, and returns results.

        Args:
            question: Natural language question.
            top_k: Number of context documents to query.

        Returns:
            Dict[str, Any]: Dictionary containing:
                "question": original query string,
                "answer": generated RAG response text,
                "retrieved_chunks": document chunks provided as context.
        """
        # 1. Retrieve most relevant book chunks
        chunks = self.retriever.retrieve(question, top_k=top_k)

        # 2. Build strict grounded prompt template
        prompt = self.prompt_builder.build(chunks, question)

        # 3. Request completion from LLM Provider
        answer = self.llm_provider.generate(prompt)

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": chunks,
        }

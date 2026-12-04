"""Integrity test for the RAG Answer Generation Engine and Prompt Builder."""

import os
import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from backend.generation.groq_provider import GroqProvider
from backend.generation.llm_provider import LLMProvider
from backend.generation.prompt_builder import PromptBuilder
from backend.generation.rag_engine import RAGEngine


class MockLLMProvider(LLMProvider):
    """Mock LLM provider to test prompt building and pipeline logic without making API calls."""

    def __init__(self, response_text: str = "Mocked RAG response", model_name: str = "mock-model"):
        self.response_text = response_text
        self.model_name = model_name
        self.last_received_prompt = ""

    def generate(self, prompt: str) -> str:
        self.last_received_prompt = prompt
        return self.response_text

    def get_model_name(self) -> str:
        return self.model_name


def test_prompt_builder() -> None:
    """Verifies that PromptBuilder correctly structures prompts and context tags."""
    print("Running PromptBuilder tests...")
    builder = PromptBuilder()

    mock_chunks = [
        {
            "chunk_id": "RI-0001-005",
            "content": "Spring Autumn Cicada reversed time.",
            "metadata": {
                "chapter_title": "Chapter 1: The heart of a demon",
                "book_id": "reverend_insanity"
            }
        },
        {
            "chunk_id": "RI-0019-002",
            "content": "A Rank six Immortal Gu.",
            "metadata": {
                "chapter_title": "Chapter 19: Rank six vital Gu",
                "book_id": "reverend_insanity"
            }
        }
    ]

    query = "What is the Spring Autumn Cicada?"
    prompt = builder.build(mock_chunks, query)

    # Assert basic constraints and content inclusion
    assert "[START OF CONTEXT]" in prompt, "Prompt missing [START OF CONTEXT] tag"
    assert "[END OF CONTEXT]" in prompt, "Prompt missing [END OF CONTEXT] tag"
    assert "User Question: What is the Spring Autumn Cicada?" in prompt, "Prompt missing user question"
    assert "I could not find this in the book" in prompt, "Prompt missing fallback instruction"
    assert "RI-0001-005" in prompt, "Prompt missing chunk ID citation label"
    assert "Spring Autumn Cicada reversed time." in prompt, "Prompt missing chunk text"
    assert "reverend_insanity" in prompt, "Prompt missing book_id field"
    
    print("[PASS] PromptBuilder tests passed.")


def test_rag_pipeline_flow() -> None:
    """Verifies the RAGEngine orchestration using a mock retriever and mock LLM."""
    print("\nRunning RAGEngine pipeline tests...")
    
    # Minimal mock retriever class
    class MockRetriever:
        def retrieve(self, query: str, top_k: int = 5, max_chapter=None):
            return [
                {
                    "chunk_id": "RI-MOCK-001",
                    "content": "Spring Autumn Cicada is Rank six.",
                    "metadata": {
                        "chapter_title": "Mock Chapter",
                        "book_id": "reverend_insanity"
                    }
                }
            ]

    mock_retriever = MockRetriever()
    mock_llm = MockLLMProvider(response_text="According to [RI-MOCK-001], the Spring Autumn Cicada is Rank six.")
    
    rag_engine = RAGEngine(retriever=mock_retriever, llm_provider=mock_llm)
    results = rag_engine.answer_question("Is it Rank six?", top_k=2)

    assert results["question"] == "Is it Rank six?", "Question mismatch in RAG output"
    assert "According to [RI-MOCK-001]" in results["answer"], "Answer was not populated correctly"
    assert len(results["retrieved_chunks"]) == 1, "Expected 1 retrieved chunk"
    assert results["retrieved_chunks"][0]["chunk_id"] == "RI-MOCK-001", "Retrieved chunk ID mismatch"
    
    print("[PASS] RAGEngine pipeline tests passed.")


def test_provider_api_key_check() -> None:
    """Verifies that GroqProvider raises configuration error when API key is missing."""
    print("\nRunning GroqProvider API key checking tests...")
    
    # Save original key
    original_key = os.environ.get("GROQ_API_KEY")
    
    # Case 1: Missing key from env
    if "GROQ_API_KEY" in os.environ:
        del os.environ["GROQ_API_KEY"]

    try:
        GroqProvider(api_key=None)
        raise AssertionError("GroqProvider did not raise RuntimeError for missing API key.")
    except RuntimeError as re:
        assert "Missing GROQ_API_KEY" in str(re), f"Unexpected runtime error message: {re}"
        print("[PASS] GroqProvider raised RuntimeError as expected for missing key.")
    finally:
        # Restore original key
        if original_key is not None:
            os.environ["GROQ_API_KEY"] = original_key


def main() -> None:
    """Runs all RAG Answer Generation integrity tests."""
    print("=== RAG Answer Generation Engine Integrity Tests ===")
    test_prompt_builder()
    test_rag_pipeline_flow()
    test_provider_api_key_check()
    print("\nAll RAG integrity tests PASSED successfully!")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as ae:
        print(f"\n[FAIL] Assertion failed: {ae}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

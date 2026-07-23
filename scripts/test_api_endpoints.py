"""Integrity test for the FastAPI Web API endpoints using TestClient."""

import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from backend.api.main import app


# Define Mock engine class
class MockRAGEngine:
    def answer_question(self, question: str, top_k: int = 5):
        return {
            "question": question,
            "answer": f"Mock answer for: {question}",
            "retrieved_chunks": [
                {
                    "chunk_id": "RI-MOCK-001",
                    "content": "Grounded mock text content.",
                    "metadata": {
                        "chapter_title": "Chapter 123: Mock Title",
                        "book_id": "reverend_insanity"
                    },
                    "score": 0.95
                }
            ]
        }


def test_health_check() -> None:
    """Verifies GET /health returns 200 OK with correct status."""
    print("Testing GET /health...")
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200, f"Expected status 200, got {response.status_code}"
        data = response.json()
        assert data == {"status": "ok"}, f"Expected {{'status': 'ok'}}, got {data}"
    print("[PASS] Health check verified.")


def test_ask_validation_errors() -> None:
    """Verifies that bad inputs trigger 422 validation errors from Pydantic."""
    print("\nTesting validation constraint checks on POST /ask...")
    with TestClient(app) as client:
        # Case 1: Empty question
        response = client.post("/ask", json={"question": "", "top_k": 5})
        assert response.status_code == 422, f"Expected 422 for empty question, got {response.status_code}"

        # Case 2: Missing question key
        response = client.post("/ask", json={"top_k": 5})
        assert response.status_code == 422, f"Expected 422 for missing question, got {response.status_code}"

        # Case 3: Invalid top_k (less than 1)
        response = client.post("/ask", json={"question": "Valid?", "top_k": 0})
        assert response.status_code == 422, f"Expected 422 for top_k=0, got {response.status_code}"

        # Case 4: Invalid top_k (greater than 20)
        response = client.post("/ask", json={"question": "Valid?", "top_k": 21})
        assert response.status_code == 422, f"Expected 422 for top_k=21, got {response.status_code}"
        
    print("[PASS] Schema validation checks verified.")


def test_ask_rag_mocked() -> None:
    """Verifies successful RAG query execution using a mocked RAGEngine state."""
    print("\nTesting Q&A response formatting via mocked RAGEngine...")
    with TestClient(app) as client:
        # Override app state after lifespan startup
        client.app.state.rag_engine = MockRAGEngine()
        response = client.post("/ask", json={"question": "Who is Fang Yuan?", "top_k": 3})
        assert response.status_code == 200, f"Expected 200, got {response.status_code}"
        
        data = response.json()
        assert "answer" in data, "Response missing 'answer'"
        assert "sources" in data, "Response missing 'sources'"
        assert data["answer"] == "Mock answer for: Who is Fang Yuan?"
        
        sources = data["sources"]
        assert len(sources) == 1, f"Expected 1 source item, got {len(sources)}"
        assert sources[0]["chunk_id"] == "RI-MOCK-001"
        assert sources[0]["chapter"] == "Chapter 123: Mock Title"
        assert abs(sources[0]["score"] - 0.95) < 1e-4
        assert sources[0]["content"] == "Grounded mock text content."
        
    print("[PASS] Grounded Q&A API response verified.")


def main() -> None:
    """Runs all FastAPI endpoint integrity tests."""
    print("=== FastAPI Web API Endpoint Integrity Tests ===")
    test_health_check()
    test_ask_validation_errors()
    test_ask_rag_mocked()
    print("\nAll Web API integrity tests PASSED successfully!")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as ae:
        print(f"\n[FAIL] API Assertion failed: {ae}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

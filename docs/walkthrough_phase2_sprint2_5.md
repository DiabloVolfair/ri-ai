# Phase 2 - Sprint 2.5: Web API Layer Walkthrough

This document describes the design, implementation, and verification results of wrapping the RAG Answer Generation Engine in a FastAPI web service for Phase 2 Sprint 2.5.

---

## 1. Web API Architecture & Design

The API wraps our existing `RAGEngine` inside a RESTful service layer, enabling client queries over HTTP.

```
  +------------------+
  |    HTTP POST     +-----------------------------------------+
  |   /ask Request   |                                         |
  +--------+---------+                                         |
           | (JSON Payload)                                    |
           v                                                   |
  +--------+---------+                                         |
  |  schemas.py      | (Validates request using Pydantic)      |
  +--------+---------+                                         |
           |                                                   |
           v                                                   |
  +--------+---------+                                         |
  |  routes.py       | <---------------------------------------+
  +--------+---------+ (Executes RAG request via App State)
           |
           v
  +--------+---------+
  |   app.state      | (Holds single pre-loaded RAGEngine)
  |  .rag_engine     |
  +--------+---------+
           |
           v
  +--------+---------+
  |  FastAPI Response| (Returns validated AskResponse JSON)
  +------------------+
```

### Key Modules:
* **`backend/api/schemas.py`**: Definess request and response validation structures using Pydantic v2:
  * `AskRequest`: Validates the question input (`str`, min length 1) and query depth constraints (`top_k` between 1 and 20, default 5).
  * `SourceItem`: Outlines citation details (`chunk_id`, `chapter`, and similarity `score`).
  * `AskResponse`: Standardizes the response format returning a grounded answer and a list of citation source items.
* **`backend/api/routes.py`**: Configures the HTTP handlers:
  * `GET /health`: Basic operational status ping returning `{"status": "ok"}`.
  * `POST /ask`: Extracts the pre-instantiated RAGEngine from the app state, executes the query, maps chunks to citation sources, and outputs `AskResponse`. General exceptions are safely caught and returned as HTTP 500 error messages.
* **`backend/api/main.py`**: Application bootstrap, configuring:
  * **Lifespan Manager**: Eagerly instantiates `SentenceTransformerProvider`, `Retriever` (loading the binary FAISS index to memory), `GroqProvider`, and `RAGEngine` exactly once during application startup.
  * **CORS Middleware**: Allows permissive access for local development integration.
* **`backend/api/__init__.py`**: Exposes the application instance.

---

## 2. Verification & Execution Results

### A. Programmatic Integrity Verification
We created a programmatic endpoint validation test suite leveraging `fastapi.testclient.TestClient` to verify health pings, validation constraints, and mocked state mappings.
```powershell
python scripts/test_api_endpoints.py
```
**Execution Output:**
```
=== FastAPI Web API Endpoint Integrity Tests ===
Testing GET /health...
=== API Server Startup: Initializing RAG Pipeline ===
[Lifespan] Initializing SentenceTransformer Provider...
[Lifespan] Initializing FAISS Retriever...
Loading FAISS index from: D:\RI-AI\ri-ai\data\faiss_index.bin
Index loading and chunk map construction completed.
[Lifespan] Initializing Groq Provider (model: llama-3.3-70b-versatile)...
[Lifespan] Creating RAGEngine orchestrator...
=== RAG Pipeline Successfully Loaded and Operational ===
=== API Server Shutdown: Cleaning Lifespan State ===
[PASS] Health check verified.

Testing validation constraint checks on POST /ask...
=== API Server Startup: Initializing RAG Pipeline ===
[Lifespan] Initializing SentenceTransformer Provider...
[Lifespan] Initializing FAISS Retriever...
Loading FAISS index from: D:\RI-AI\ri-ai\data\faiss_index.bin
Index loading and chunk map construction completed.
[Lifespan] Initializing Groq Provider (model: llama-3.3-70b-versatile)...
[Lifespan] Creating RAGEngine orchestrator...
=== RAG Pipeline Successfully Loaded and Operational ===
=== API Server Shutdown: Cleaning Lifespan State ===
[PASS] Schema validation checks verified.

Testing Q&A response formatting via mocked RAGEngine...
=== API Server Startup: Initializing RAG Pipeline ===
[Lifespan] Initializing SentenceTransformer Provider...
[Lifespan] Initializing FAISS Retriever...
Loading FAISS index from: D:\RI-AI\ri-ai\data\faiss_index.bin
Index loading and chunk map construction completed.
[Lifespan] Initializing Groq Provider (model: llama-3.3-70b-versatile)...
[Lifespan] Creating RAGEngine orchestrator...
=== RAG Pipeline Successfully Loaded and Operational ===
=== API Server Shutdown: Cleaning Lifespan State ===
[PASS] Grounded Q&A API response verified.

All Web API integrity tests PASSED successfully!
```

### B. End-to-End API Query
Started the local Uvicorn ASGI server:
```powershell
uvicorn backend.api.main:app --port 8000
```
Queried the server locally using python's built-in `urllib` package to execute the POST request:
```python
import urllib.request, json
req = urllib.request.Request(
    'http://127.0.0.1:8000/ask',
    data=json.dumps({'question': 'What is the Spring Autumn Cicada?', 'top_k': 3}).encode(),
    headers={'Content-Type': 'application/json'}
)
res = urllib.request.urlopen(req)
print(json.dumps(json.loads(res.read().decode()), indent=2))
```

**JSON Response Output:**
```json
{
  "answer": "The Spring Autumn Cicada is a rank six time path Immortal Gu [RI-1477-001]. It was created by Red Lotus Demon Venerable, one of the ten venerables in human history, and is his vital Gu [RI-1477-001]. The Spring Autumn Cicada has the ability to let a Gu Immortal sacrifice everything they have as fuel to move in the River of Time, carrying their will upstream towards the past [RI-1477-001]. It is described as looking like a cicada, with a brown and yellow head and stomach, and huge, translucent wings resembling two overlapping tree leaves [RI-1477-001].",
  "sources": [
    {
      "chunk_id": "RI-1477-001",
      "chapter": "Chapter 1477: Copper Dragonfish",
      "score": 0.7228713035583496
    },
    {
      "chunk_id": "RI-0019-002",
      "chapter": "Chapter 19: Rank six vital Gu, The Spring Autumn Cicada!",
      "score": 0.6823170781135559
    },
    {
      "chunk_id": "RI-0099-001",
      "chapter": "Chapter 99: Human, not God",
      "score": 0.672866702079773
    }
  ]
}
```

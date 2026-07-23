# RI-AI Project Roadmap

This document outlines the high-level roadmap and current development status for the RI-AI RAG system.

---

## Phase 0: Project Initialization
* **Goal**: Define initial repository structure, standards, and configuration.
* **Status**: `COMPLETED`
* **Walkthroughs**: None

---

## Phase 1: Knowledge Extraction
* **Goal**: Extract structured chapter text and publication metadata from source EPUB files.
* **Status**: `COMPLETED`
* **Deliverables**:
  * [x] Read source EPUB files using `EbookLib`
  * [x] Extract chapters, stripping HTML tags while keeping structural consistency
  * [x] Generate UUID `id` values for chapters and track `raw_text` and `clean_content`
  * [x] Generate raw chapters JSON file (`data/chapters.json`)
* **Walkthroughs**:
  * [Phase 1 Sprint 1 EPUB Extraction Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_sprint1_improvements.md)

---

## Phase 2: Knowledge Processing & Retrieval Engine
* **Goal**: Preprocess raw data, chunk it semantically, generate vector embeddings, compile vector search indexes, and build grounded LLM generation & API web servers.
* **Status**: `COMPLETED`
* **Deliverables**:
  * **Sprint 2.1: Preprocessing & Cleaning**
    * [x] Standardize line endings (`\n`) and normalize paragraphs
    * [x] Filter out invisible spaces, zero-width characters, and HTML artifact tags
    * [x] Save normalized chapters to `data/cleaned_chapters.json`
  * **Sprint 2.2A: Semantic Chunking**
    * [x] Score paragraph boundaries based on scene breaks, monologue shifts, dialogues, locations, or temporal changes
    * [x] Segment chapters into logical chunks within targets of ~500 words
    * [x] Store navigation links (`previous_chunk` and `next_chunk`) and SHA-256 content hashes
    * [x] Save chunk lists to `data/knowledge_chunks.json`
  * **Sprint 2.2B: Embedding Generation**
    * [x] Instantiate local abstract model providers using `SentenceTransformers`
    * [x] Generate 1024-dimensional normalized vectors in batches using `BAAI/bge-large-en-v1.5`
    * [x] Validate output L2 normalization and verify no NaN/Inf vector values
    * [x] Save embeddings output to `data/knowledge_embeddings.json`
  * **Sprint 2.3: FAISS Retrieval Engine**
    * [x] Add multi-book `book_id` schema support across chunks and embeddings
    * [x] Compile binary FAISS IndexFlatIP exact inner product search index (`data/faiss_index.bin`)
    * [x] Implement memory-mapped retriever joining FAISS sequential IDs with chunk metadata
    * [x] Add interactive query test CLI client and automated programmatic integrity validation checks
  * **Sprint 2.4: RAG Answer Generation**
    * [x] Create abstract `LLMProvider` interface matching the provider architecture pattern
    * [x] Implement concrete `GroqProvider` wrapping the official Groq SDK for API key authentication
    * [x] Add strict grounded prompt constraints via `PromptBuilder` (requiring inline citations or exact fallback statement)
    * [x] Orchestrate retrieval, prompting, and text completion via `RAGEngine`
    * [x] Implement CLI client query tool (`scripts/ask_book.py`) and automated programmatic integrity validation checks
  * **Sprint 2.5: Web API Layer**
    * [x] Wrap RAGEngine in a RESTful FastAPI web application
    * [x] Configure modern `lifespan` manager to initialize embedding models and FAISS indexes exactly once at server startup
    * [x] Expose GET `/health` and POST `/ask` endpoints with Pydantic request/response model schema validations
    * [x] Enable permissive CORS configurations for seamless local integration
    * [x] Build programmatic TestClient validation suites executing health checks, validation constraints, and mocked RAG queries
* **Walkthroughs**:
  * [Phase 2 Sprint 2.1 Knowledge Cleaning Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint1.md)
  * [Phase 2 Sprint 2.2A Rule-Based Semantic Chunking Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2.md)
  * [Phase 2 Sprint 2.2B Embedding Generation Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2B.md)
  * [Phase 2 Sprint 2.3 Vector Index & Retrieval Engine Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_3.md)
  * [Phase 2 Sprint 2.4 RAG Answer Generation Engine Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_4.md)
  * [Phase 2 Sprint 2.5 Web API Layer Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_5.md)

---

## Phase 3: User Interface (Next Phase)
* **Goal**: Construct a premium, beautiful frontend chat client.
* **Status**: `PLANNED / NEXT`
* **Deliverables**:
  * [ ] Construct a React/Next.js frontend interface
  * [ ] Add conversation history/memory tracking
  * [ ] Support dynamic multi-book query configurations

---

## Phase 4: Production & Deployment
* **Goal**: Containerize the app and deploy with monitoring.
* **Status**: `PLANNED`
# RI-AI

RI-AI is a specialized Retrieval-Augmented Generation (RAG) system built over the web novel *"Reverend Insanity"*. The system aims to provide accurate, contextually grounded answers to queries regarding the novel's complex lore, characters, and events, relying exclusively on the text without invoking external knowledge or hallucinations.

---

## Architecture Overview

Below is the conceptual architecture pipeline showing how source content flows from the raw EPUB format to clean, indexed vector retrieval:

```
  +--------------------------+
  |    ReverendInsanity.epub |  [Source EPUB Book]
  +-------------+------------+
                |  (scripts/extract_book.py)
                v
  +--------------------------+
  |     data/chapters.json   |  [Phase 1: Raw Extraction]
  +-------------+------------+
                |  (scripts/clean_book.py)
                v
  +--------------------------+
  | data/cleaned_chapters.json | [Phase 2 Sprint 2.1: Preprocessing & Cleaning]
  +-------------+------------+
                |  (scripts/chunk_book.py)
                v
  +--------------------------+
  | data/knowledge_chunks.json | [Phase 2 Sprint 2.2A: Semantic Chunking]
  +-------------+------------+
                |  (scripts/embed_book.py)
                v
  +----------------------------+
  | data/knowledge_embeddings.json | [Phase 2 Sprint 2.2B: Vector Embeddings]
  +-------------+--------------+
                |  (scripts/build_index.py)
                v
  +--------------------------+
  |   data/faiss_index.bin   |  [Phase 2 Sprint 2.3: FAISS Vector Indexing]
  +-------------+------------+
                |  (scripts/query_test.py)
                v
  +--------------------------+
  |    Query & Retrieval     |  [Top-K Document Matches (Score, Preview, Join)]
  +-------------+------------+
                |  (scripts/ask_book.py)
                v
  +--------------------------+
  |  LLM Answer Generation   |  [Phase 2 Sprint 2.4: Context-Grounded Answer (Groq)]
  +-------------+------------+
                |
                v
  +--------------------------+
  |      [Future: UI]        |  [Phase 3: Web Front-End Interface]
  +--------------------------+
```

---

## Tech Stack

* **Language**: Python 3
* **EPUB & HTML Processing**: `EbookLib` (parsing), `BeautifulSoup4` (text extraction and tags removal)
* **Embedding Model**: Local `SentenceTransformers` using the **`BAAI/bge-large-en-v1.5`** model (producing 1024-dimensional normalized embeddings)
* **LLM Answer Generation**: `Groq Cloud API` (utilizing `llama-3.3-70b-versatile` for context-grounded completions)
* **Numeric Computing**: `PyTorch` (GPU/CPU execution), `NumPy`
* **Vector Index**: `FAISS` (`faiss-cpu`) using `IndexFlatIP` (exact Inner Product cosine search)
* **Environment & Config**: `python-dotenv` (local env loading)
* **CLI Layout & Styling**: `rich` terminal graphics library

---

## Folder Structure

```
ri-ai/
├── backend/            # Source packages and abstraction layers
│   ├── parser/         # EPUB parsing and serialization models
│   ├── preprocessing/  # Text cleaning filters and whitespace normalizers
│   ├── chunking/       # Rule-based semantic paragraph chunk splitters
│   ├── embeddings/     # SentenceTransformer embeddings provider and validators
│   ├── retrieval/      # FAISS index building and Retriever lookup engine
│   └── generation/     # RAG prompt compiling and LLM provider logic
├── scripts/            # Executable CLI pipelines and tests
│   ├── extract_book.py # EPUB to raw chapters JSON
│   ├── clean_book.py   # Cleans zero-width characters and spaces
│   ├── chunk_book.py   # Performs semantic chapter splitting
│   ├── embed_book.py   # Generates BGE embeddings in batches
│   ├── build_index.py   # Builds local binary FAISS IndexFlatIP
│   ├── query_test.py    # CLI search client displaying Rich tabular results
│   ├── ask_book.py     # CLI client querying the book and generating grounded answers
│   ├── test_retrieval_integrity.py  # Validation test suite for retriever engine
│   └── test_rag_integrity.py        # Validation test suite for generation engine
├── data/               # Local databases, binary indices, and source books
├── docs/               # Walkthrough logs, development roadmap, and standards
└── README.md           # Project documentation and setup guide
```

---

## Setup & Running Instructions

> [!NOTE]
> All files stored in the `data/` folder (such as `chapters.json`, `cleaned_chapters.json`, `knowledge_chunks.json`, `knowledge_embeddings.json`, `faiss_index.bin`, and `faiss_index_metadata.json`) are generated dynamically by running the pipeline scripts (`extract_book.py -> clean_book.py -> chunk_book.py -> embed_book.py -> build_index.py`). These artifact files, along with the source `.epub` novels, are not tracked in Git due to their size.


### 1. Prerequisites
Install all pipeline dependencies:
```bash
pip install EbookLib beautifulsoup4 numpy torch sentence-transformers faiss-cpu rich groq python-dotenv
```

### 2. Configure Environment Key
Create a `.env` file in the project root containing your Groq API credentials. A placeholder template is provided in [.env.example](file:///d:/RI-AI/ri-ai/.env.example):
```env
GROQ_API_KEY=your_groq_api_key_here
```
*Note: The `.env` file containing your actual credentials is automatically ignored by Git and should never be checked in.*

### 2. Executing the Pipeline Stages
To process the book from raw EPUB file to vector retrieval, run the following commands sequentially from the project root directory:

* **Step 1: Extract Raw Text**
  ```bash
  python scripts/extract_book.py
  ```
  *Parses the EPUB file and serializes raw chapter text and Dublin Core metadata to `data/chapters.json`.*

* **Step 2: Preprocess and Clean Text**
  ```bash
  python scripts/clean_book.py
  ```
  *Normalizes whitespace, fixes line endings, and removes corrupted formatting characters, outputs to `data/cleaned_chapters.json`.*

* **Step 3: Chunk Content Semantically**
  ```bash
  python scripts/chunk_book.py
  ```
  *Partitions chapters into chronological semantic chunks (based on scenes, dialogues, locations, or time transitions) and saves to `data/knowledge_chunks.json`.*

* **Step 4: Generate Vector Embeddings**
  ```bash
  python scripts/embed_book.py
  ```
  *Uses BGE Large to generate 1024-dimensional normalized vectors in batches, outputting to `data/knowledge_embeddings.json`.*

* **Step 5: Build FAISS Index**
  ```bash
  python scripts/build_index.py
  ```
  *Builds the local FAISS Flat IP index and writes `data/faiss_index.bin` and mapping schema `data/faiss_index_metadata.json`.*

* **Step 6: Query Test Retrieval**
  ```bash
  python scripts/query_test.py --query "Fang Yuan spring autumn cicada" -k 5
  ```
  *Queries the vector space and prints a formatted CLI table containing similarity scores, matching chapters, and previews.*

* **Step 7: Ask Question (RAG Answer Generation)**
  ```bash
  python scripts/ask_book.py --question "What is the Spring Autumn Cicada?"
  ```
  *Asks a question, retrieves the top-K chunks, and invokes the Groq Cloud API to generate a strictly context-grounded answer with inline citations.*

* **Step 8: Start Web API Server**
  ```bash
  uvicorn backend.api.main:app --port 8000
  ```
  *Starts the REST API server locally. The embedding models and FAISS index are eagerly loaded exactly once. You can interactively test queries at `http://127.0.0.1:8000/docs` (Swagger UI) or send REST calls.*

---

## Sample RAG Execution Output

Below is an end-to-end example of querying the system using `scripts/ask_book.py`:

```
=== Grounded RAG Query ===
Question: 'What is the Spring Autumn Cicada?'
Retrieving Top-K Contexts: 5

Initializing embedding provider & retriever...
Initializing Groq client (using model: llama-3.3-70b-versatile)...
Querying FAISS and generating answer via Groq...
Loading FAISS index from: D:\RI-AI\ri-ai\data\faiss_index.bin
Loading mapping metadata from: D:\RI-AI\ri-ai\data\faiss_index_metadata.json
Loading chunks for join from: D:\RI-AI\ri-ai\data\knowledge_chunks.json
Index loading and chunk map construction completed.
Answer generated in 2.004 seconds.

+------------------------------ Grounded Answer ------------------------------+
|                                                                             |
|  The Spring Autumn Cicada is a rank six time path Immortal Gu               |
|  [RI-1477-001], created by Red Lotus Demon Venerable, one of the ten        |
|  venerables in human history [RI-1477-001]. It has the ability to let a Gu  |
|  Immortal sacrifice everything they had as fuel to move in the River of     |
|  Time, carrying their will upstream towards the past [RI-1477-001]. The     |
|  Spring Autumn Cicada is also known for its incredible ability to be        |
|  reborn, allowing its user to reverse time [RI-0001-005]. However, it has   |
|  a major flaw, which is that it attracts bad luck, weakening the owner's    |
|  luck at all times [RI-1477-001].                                           |
|                                                                             |
+-----------------------------------------------------------------------------+

=== Context Sources Passed to LLM ===
+-----------------------------------------------------------------------------+
| Source ID    | Chapter                    | Book ID            |  Sim Score |
|--------------+----------------------------+--------------------+------------|
| RI-1477-001  | Chapter 1477: Copper       | reverend_insanity  |     0.7229 |
|              | Dragonfish                 |                    |            |
| RI-0019-002  | Chapter 19: Rank six vital | reverend_insanity  |     0.6823 |
|              | Gu, The Spring Autumn      |                    |            |
|              | Cicada!                    |                    |            |
| RI-0099-001  | Chapter 99: Human, not God | reverend_insanity  |     0.6729 |
| RI-0001-005  | Chapter 1: The heart of a  | reverend_insanity  |     0.6722 |
|              | demon never has regret     |                    |            |
|              | even in death              |                    |            |
| RI-0383-003  | Chapter 383: Profound      | reverend_insanity  |     0.6620 |
|              | Concept of the Universe,   |                    |            |
|              | Red Lotus Demon Venerable  |                    |            |
+-----------------------------------------------------------------------------+
```

---

## Sample Web API Request & Response

### 1. Start the Server
Start the local FastAPI web server:
```bash
uvicorn backend.api.main:app --port 8000
```

### 2. Send POST Request
Query the `/ask` endpoint:
```bash
curl.exe -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the Spring Autumn Cicada?", "top_k": 3}'
```

### 3. JSON Response Payload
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

---

## Current Project Status

### Completed Phases & Sprints
* **Phase 1: Raw Parsing and Extraction**
  * [x] [EPUB Extraction Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_sprint1_improvements.md) (Sprint 1)
* **Phase 2: Knowledge Processing & Retrieval Engine**
  * [x] [Knowledge Cleaning Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint1.md) (Sprint 2.1)
  * [x] [Rule-Based Chunking Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2.md) (Sprint 2.2A)
  * [x] [Embedding Generation Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2B.md) (Sprint 2.2B)
  * [x] [FAISS Vector Retrieval Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_3.md) (Sprint 2.3)
  * [x] [RAG Answer Generation Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_4.md) (Sprint 2.4)
  * [x] [Web API Layer Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_5.md) (Sprint 2.5)

### Next Steps
* **Phase 3: User Interface**
  * [ ] Construct a beautiful React/Next.js frontend chat client
  * [ ] Support conversation memory/history
  * [ ] Support multi-book query configurations


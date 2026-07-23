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
                |
                v
  +--------------------------+
  | [Future: LLM Answer Gen] |  [Phase 3: Generation (Downstream)]
  +--------------------------+
```

---

## Tech Stack

* **Language**: Python 3
* **EPUB & HTML Processing**: `EbookLib` (parsing), `BeautifulSoup4` (text extraction and tags removal)
* **Embedding Model**: Local `SentenceTransformers` using the **`BAAI/bge-large-en-v1.5`** model (producing 1024-dimensional normalized embeddings)
* **Numeric Computing**: `PyTorch` (GPU/CPU execution), `NumPy`
* **Vector Index**: `FAISS` (`faiss-cpu`) using `IndexFlatIP` (exact Inner Product cosine search)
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
│   └── retrieval/      # FAISS index building and Retriever lookup engine
├── scripts/            # Executable CLI pipelines and tests
│   ├── extract_book.py # EPUB to raw chapters JSON
│   ├── clean_book.py   # Cleans zero-width characters and spaces
│   ├── chunk_book.py   # Performs semantic chapter splitting
│   ├── embed_book.py   # Generates BGE embeddings in batches
│   ├── build_index.py   # Builds local binary FAISS IndexFlatIP
│   ├── query_test.py    # CLI search client displaying Rich tabular results
│   └── test_retrieval_integrity.py  # Automation integrity test suite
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
pip install EbookLib beautifulsoup4 numpy torch sentence-transformers faiss-cpu rich
```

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

---

## Current Project Status

### Completed Phases & Sprints
* **Phase 1: Raw Parsing and Extraction**
  * [x] [EPUB Extraction Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_sprint1_improvements.md) (Sprint 1)
* **Phase 2: Knowledge Processing Pipeline**
  * [x] [Knowledge Cleaning Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint1.md) (Sprint 2.1)
  * [x] [Rule-Based Chunking Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2.md) (Sprint 2.2A)
  * [x] [Embedding Generation Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2B.md) (Sprint 2.2B)
  * [x] [FAISS Vector Retrieval Walkthrough](file:///d:/RI-AI/ri-ai/docs/walkthrough_phase2_sprint2_3.md) (Sprint 2.3)

### Next Steps
* **Phase 3: Answer Generation Engine**
  * [ ] LLM integration (local/API)
  * [ ] Prompt construction templates with retrieved context assembly
  * [ ] End-to-end RAG answer evaluation

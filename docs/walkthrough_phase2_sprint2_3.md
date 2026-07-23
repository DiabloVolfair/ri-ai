# Phase 2 - Sprint 2.3: Vector Index & Retrieval Engine Walkthrough

This document describes the design, implementation, data models, and verification results of the local FAISS-based vector index and retrieval engine in Phase 2 Sprint 2.3.

---

## 1. Engine Architecture

The retrieval engine provides a fast, CPU-bound vector similarity search module designed to query precomputed text chunk embeddings and retrieve their full text context and metadata.

```mermaid
graph TD
    A[data/knowledge_embeddings.json] -->|1. Build Index| B[scripts/build_index.py]
    B -->|2. Instantiate| C[backend/retrieval/index_builder.py: IndexBuilder]
    C -->|3. Create & Add Vectors| D[FAISS IndexFlatIP]
    C -->|4. Save Binary Index| E[data/faiss_index.bin]
    C -->|5. Save Mappings & Metadata| F[data/faiss_index_metadata.json]
    
    G[Query: 'Fang Yuan spring autumn cicada'] -->|6. Search| H[scripts/query_test.py]
    H -->|7. Instantiate| I[backend/retrieval/retriever.py: Retriever]
    I -->|8. Embed Query| J[backend/embeddings/sentence_transformer_provider.py]
    I -->|9. Search Index| E
    E -->|10. Sequential ID Matches| I
    I -->|11. Lookup Chunk IDs| F
    I -->|12. Join Full Texts| K[data/knowledge_chunks.json]
    K -->|13. Returned Matches| H
```

### Module Breakdown:
* **`backend/retrieval/config.py`**: Houses configuration paths, parameters, and design notes about current scale and future index options (e.g., IVF/HNSW).
* **`backend/retrieval/index_builder.py`**: Extracts normalized embeddings from `knowledge_embeddings.json`, builds a CPU-based `faiss.IndexFlatIP` index, and serializes the index and sidecar mapping file containing the insertion-ordered `chunk_id`s and `book_id`s.
* **`backend/retrieval/retriever.py`**: Coordinates the query embedding lifecycle using the shared `EmbeddingProvider`, executes vector queries against the FAISS index, and performs an in-memory join against loaded chunks from `knowledge_chunks.json` for $O(1)$ context resolution.
* **`scripts/build_index.py`**: CLI executable to trigger index construction and output metrics.
* **`scripts/query_test.py`**: CLI executable using `rich` tabular formatting to test search accuracy and view similarity scores.
* **`scripts/test_retrieval_integrity.py`**: Comprehensive programmatic integrity script checking mapping counts, exact-match correctness, and response schema.

---

## 2. Multi-Book Scalability Design

### Book ID Schema Field
To prevent future reprocessing of existing data as the project scales to multiple novels, a `book_id` field has been added to:
1. `ChunkMetadata` (`backend/chunking/models.py`)
2. `EmbeddingRecord` (`backend/embeddings/models.py`)
3. The generated vector mapping entries in `faiss_index_metadata.json`

Existing datasets (`knowledge_chunks.json` and `knowledge_embeddings.json`) were migrated successfully using a database migration script to set `"book_id": "reverend_insanity"` for all records.

### Vector Index Scaling Strategy
The FAISS configuration uses **`IndexFlatIP`** (Flat Inner Product). Because our vectors are L2-normalized, computing the inner product is mathematically equivalent to computing the Cosine Similarity.
* **Current Scale (~9K vectors)**: A flat exact search has an execution time of less than **1 millisecond** and is extremely accurate.
* **Large Scale (100K+ vectors)**: If the system scales to multiple books, exact flat searches could experience performance degradation. Under those conditions, we should transition to:
  * **`IndexIVFFlat`**: An inverted file structure partitioning vectors into Voronoi cells to search only a subset of centroids.
  * **`IndexHNSWFlat`**: A graph-based hierarchical navigable small world approximation trading a fraction of accuracy for high-speed logarithmic time complexity searches.

---

## 3. Verification & Execution Results

### A. Index Building
The pipeline was run to convert precomputed embeddings to a binary index:
```powershell
python scripts/build_index.py
```
**Output Output:**
```
=== FAISS Index Building Pipeline ===
Embeddings Source: d:\RI-AI\ri-ai\data\knowledge_embeddings.json
Target Index Path: d:\RI-AI\ri-ai\data\faiss_index.bin
Target Metadata:   d:\RI-AI\ri-ai\data\faiss_index_metadata.json
=====================================
Loading precomputed embeddings from: d:\RI-AI\ri-ai\data\knowledge_embeddings.json
Loaded 9259 embedding records.
Embedding metadata: model=BAAI/bge-large-en-v1.5, dimension=1024, normalized=True
Building FAISS IndexFlatIP with dimension 1024...
Saving binary FAISS index to: d:\RI-AI\ri-ai\data\faiss_index.bin
Saving mapping metadata to: d:\RI-AI\ri-ai\data\faiss_index_metadata.json
FAISS index built and saved successfully in 1.48 seconds.

=== BUILD SUCCESS REPORT ===
Total Chunks Indexed:  9259
Vector Dimensions:     1024
Embedding Model:       BAAI/bge-large-en-v1.5
Time Taken:            1.481 seconds
============================
```

### B. Interactive Query CLI
Search querying was tested using:
```powershell
python scripts/query_test.py --query "Fang Yuan spring autumn cicada" -k 5
```
**Tabular Search Results:**
```
=== FAISS Retrieval Test ===
Query: 'Fang Yuan spring autumn cicada'
Top-K: 5

Initializing SentenceTransformer provider...
Loading index and executing search...
Loading FAISS index from: d:\RI-AI\ri-ai\data\faiss_index.bin
Loading mapping metadata from: d:\RI-AI\ri-ai\data\faiss_index_metadata.json
Loading chunks for join from: D:\RI-AI\ri-ai\data\knowledge_chunks.json
Index loading and chunk map construction completed.
Search completed in 3.6653 seconds.

                         Top 5 Search Results for: 'Fang Yuan spring autumn cicada'                          
┌──────┬────────┬─────────────┬──────────────────────────────────────┬──────────────────────────────────────────┐
│ Rank │ Score  │ Chunk ID    │ Chapter                              │ Text Preview                             │
├──────┼────────┼─────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│  1   │ 0.8143 │ RI-0001-005 │ Chapter 1: The heart of a demon      │ At the very same moment, a pair of       │
│      │        │             │ never has regret even in death       │ clear eyes quietly looked at the same    │
│      │        │             │ (reverend_insanity)                  │ lights sparkling in the night, full of   │
│      │        │             │                                      │ complex feelings inside.  "Gu Yue        │
│      │        │             │                                      │ Village, this is 500 years ago?! Looks   │
│      │        │             │                                      │ like the Spring Autumn Cicada really     │
│      │        │             │                                      │ worked…...                               │
├──────┼────────┼─────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│  2   │ 0.7937 │ RI-0001-002 │ Chapter 1: The heart of a demon      │ ...He used the Spring Autumn Cicada that │
│      │        │             │ never has regret even in death       │ he had spent a good hundred years        │
│      │        │             │ (reverend_insanity)                  │ crafting to successfully travel back in  │
│      │        │             │                                      │ time!  Just as he succeeded, the base    │
│      │        │             │                                      │ of the demon sect and the surrounding    │
│      │        │             │                                      │ mountains collapsed. Fang Yuan was...    │
├──────┼────────┼─────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│  3   │ 0.7719 │ RI-0004-006 │ Chapter 4: Gu Yue Fang Yuan          │ ...This was his first time witnessing    │
│      │        │             │ (reverend_insanity)                  │ Spring Autumn Cicada.  Gu are the        │
│      │        │             │                                      │ essence of heaven and earth, the         │
│      │        │             │                                      │ vehicles of the Dao. Spring Autumn       │
│      │        │             │                                      │ Cicada was a Rank six Gu, a legendary    │
│      │        │             │                                      │ existence. Fang Yuan could feel...       │
├──────┼────────┼─────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│  4   │ 0.7675 │ RI-0001-001 │ Chapter 1: The heart of a demon      │ ...Spring Autumn Cicada... spring and    │
│      │        │             │ never has regret even in death       │ autumn...  He was sure he had            │
│      │        │             │ (reverend_insanity)                  │ succeeded!  Fang Yuan slowly looked      │
│      │        │             │                                      │ around him. The dark sky of the night    │
│      │        │             │                                      │ was covered with light rain. The         │
│      │        │             │                                      │ mountain breeze was blowing...           │
├──────┼────────┼─────────────┼──────────────────────────────────────┼──────────────────────────────────────────┤
│  5   │ 0.7570 │ RI-0005-004 │ Chapter 5: Equal distribution of     │ ...In this world, Gu are classified into │
│      │        │             │ benefits (reverend_insanity)         │ Rank one to Rank nine.  The Spring       │
│      │        │             │                                      │ Autumn Cicada was a Rank six Gu. It was  │
│      │        │             │                                      │ the kind of Gu that cannot be used but   │
│      │        │             │                                      │ only nurtured.  Fang Yuan had paid...    │
└──────┴────────┴─────────────┴──────────────────────────────────────┴──────────────────────────────────────────┘
```

### C. Programmatic Integrity Verification
An integrity test script was created to execute unit tests on the index builder, database mappings, and retriever self-consistency.
```powershell
python scripts/test_retrieval_integrity.py
```
**Verification Log:**
```
=== Running Retrieval Integrity Tests ===
Initializing embedding provider...
Loading FAISS index...
Loading FAISS index from: d:\RI-AI\ri-ai\data\faiss_index.bin
Loading mapping metadata from: d:\RI-AI\ri-ai\data\faiss_index_metadata.json
Loading chunks for join from: D:\RI-AI\ri-ai\data\knowledge_chunks.json
Index loading and chunk map construction completed.
Total vectors in FAISS index: 9259
Total mappings loaded:        9259
Metadata mappings and book_id fields validated successfully.

Performing exact-match query for chunk: RI-0001-005
Top match chunk ID: RI-0001-005
Top match similarity score: 1.000000
Exact match test passed successfully!

Performing general query: 'Spring Autumn Cicada rebirth demon sect'
Top matches:
  1. [RI-0001-002] score=0.8173 | chapter='Chapter 1: The heart of a demon never has regret even in death'
     Preview: ...He used the Spring Autumn Cicada that he had spent a good hundred years crafting to successfully...
  2. [RI-0001-005] score=0.7937 | chapter='Chapter 1: The heart of a demon never has regret even in death'
     Preview: At the very same moment, a pair of clear eyes quietly looked at the same lights sparkling in the n...
  3. [RI-0019-002] score=0.7788 | chapter='Chapter 19: Rank six vital Gu, The Spring Autumn Cicada!'
     Preview: "I didn't think the Spring Autumn Cicada would actually follow me and be reborn together!  So it's ...

All integrity checks PASSED successfully!
```
All system checks passed without errors.

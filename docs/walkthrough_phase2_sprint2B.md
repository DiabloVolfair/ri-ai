# Phase 2 - Sprint 2.2B: Embedding Generation Engine Walkthrough

This document describes the design, provider abstraction, data validation, and execution results of the Embedding Generation Engine in Phase 2 Sprint 2.2B.

---

## 1. Engine Architecture

The Embedding Generation Engine processes semantically partitioned chunks into vector embeddings using a pluggable architecture:

```mermaid
graph TD
    A[data/knowledge_chunks.json] -->|1. Load Chunks| B[scripts/embed_book.py]
    B -->|2. Get Config| C[backend/embeddings/config.py]
    B -->|3. Instantiate Provider| D[backend/embeddings/sentence_transformer_provider.py]
    D -->|Implements| E[backend/embeddings/provider.py: EmbeddingProvider]
    B -->|4. Orchestrate Embedding| F[backend/embeddings/embedding_engine.py]
    F -->|5. Generate Vectors| D
    B -->|6. Quality Checks| G[backend/embeddings/validators.py]
    G -->|Validate| H[data/knowledge_embeddings.json]
```

### Module Breakdown:
* **`config.py`**: Declares default parameters (model name, batch size, target device, normalization) to avoid inline literals.
* **`provider.py`**: Defines the abstract `EmbeddingProvider` interface. The rest of the engine only interacts with this interface, ensuring pluggability.
* **`sentence_transformer_provider.py`**: Implements `EmbeddingProvider` locally using `sentence-transformers` and `torch`.
* **`models.py`**: Declares type-safe Python dataclasses matching the database-ready and root JSON schemas.
* **`validators.py`**: Enforces quality assertions on output vectors (completeness, non-duplication, dimensions, normalization, and absence of NaN/Inf).
* **`embedding_engine.py`**: Coordinates text extraction, provider batched inference, and metadata assembly.
* **`embed_book.py`**: The CLI executable linking all stages, timing the run, verifying outputs, and writing JSON.

---

## 2. Pluggable Provider Interface

The abstract `EmbeddingProvider` interface is defined as:

```python
class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        pass
```

The default concrete implementation `SentenceTransformerProvider` instantiates `SentenceTransformer("BAAI/bge-large-en-v1.5")` and sets `max_seq_length = 512` to handle chunks within context constraints.

---

## 3. Data Model Schema

### Output File Structure (`data/knowledge_embeddings.json`)
The output schema is designed for downstream retrieval indexing and excludes the original chunk texts to prevent redundancy:

```json
{
  "schema_version": "1.0.0",
  "embedding_metadata": {
    "model": "BAAI/bge-large-en-v1.5",
    "provider": "sentence_transformer",
    "dimension": 1024,
    "normalized": true,
    "total_embeddings": 9259,
    "generated_at": "2026-07-22T20:37:44Z"
  },
  "processing_history": [
    {
      "stage": "knowledge_extraction",
      "timestamp": "2026-07-21T11:59:37Z",
      "version": "0.1.0",
      "input_file": "ReverendInsanity.epub"
    },
    ...
    {
      "stage": "knowledge_embeddings",
      "timestamp": "2026-07-22T20:37:44Z",
      "version": "1.0.0",
      "input_file": "knowledge_chunks.json"
    }
  ],
  "embeddings": [
    {
      "chunk_id": "RI-0001-001",
      "embedding": [0.0123, -0.0456, ...],
      "embedding_metadata": {
        "model": "BAAI/bge-large-en-v1.5",
        "model_version": "1.0.0",
        "dimension": 1024,
        "normalized": true,
        "generated_at": "2026-07-22T20:37:44Z"
      },
      "quantized_embedding": null,
      "index_id": null,
      "vector_store": null
    },
    ...
  ]
}
```

---

## 4. Quality Validation Rules

The `validators.py` module verifies every generated run before writing:
1. **Embedding Count Alignment**: Asserts that `len(embeddings) == len(chunk_ids)`.
2. **No Duplicates**: Verifies no `chunk_id` is written twice.
3. **Dimension Consistency**: Checks that each vector length matches the configured model dimension (1024 for `bge-large-en-v1.5`).
4. **Value Sanity**: Asserts there are no `NaN` or `Infinity` elements in vectors.
5. **Normalization Validation**: If normalization is enabled, computes the Euclidean magnitude $\sqrt{\sum x_i^2}$ for each vector and asserts it is `1.0` (with a margin of tolerance `1e-4`).

---

## 5. Execution Performance Report

The pipeline was executed successfully with the following metrics:

| Metric | Value |
| :--- | :--- |
| **Model Name** | `BAAI/bge-large-en-v1.5` |
| **Provider** | `sentence_transformer` |
| **Dimension** | `1024` |
| **Device** | `cpu` |
| **Batch Size** | `32` |
| **Chunks Processed** | `9,259` |
| **Time Taken** | `11,581.02 seconds` (~3.2 hours) |
| **Throughput** | `0.80 embeddings/sec` |
| **Validation Status** | **`PASS`** |

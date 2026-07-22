# Phase 2 - Sprint 2.2A: Rule-Based Semantic Chunking Engine Walkthrough

This document describes the design, heuristics, and validation strategy implemented for the Rule-Based Semantic Chunking Engine in Phase 2 Sprint 2.2A.

---

## 1. Engine Architecture

The chunking engine takes preprocessed JSON data and partitions it into structured semantic units:

```mermaid
graph TD
    A[data/cleaned_chapters.json] -->|1. Load Chapters| B[scripts/chunk_book.py]
    B -->|2. Score paragraph gaps| C[backend/chunking/semantic_chunker.py]
    C -->|3. Evaluate constraints| D[backend/chunking/config.py & rules.py]
    D -->|4. Generate navigation & hashes| E[backend/chunking/models.py]
    E -->|5. Validate quality| F[data/knowledge_chunks.json]
```

### Flow details:
- **`config.py`**: Isolates all size constraints (min/target/max words) and score thresholds to enable easy optimization tuning.
- **`rules.py`**: Isolates regex patterns and keywords used for boundary identification and classification.
- **`models.py`**: Declares models with deterministic naming formatting (`RI-XXXX-YYY`), navigation coordinates, hashes, and classification metrics.
- **`semantic_chunker.py`**: Computes paragraph gaps scores and parses content.
- **`chunk_book.py`**: Executable script linking navigation sequences, validating against rules, printing summaries, and writing outputs.

---

## 2. Boundary Detection Heuristics

The engine uses a deterministic scoring strategy to evaluate transitions between consecutive paragraphs `i` and `i+1`:

1. **Scene breaks (`score = 10`)**: An explicit divider (like `...` or `***` on a line by itself) triggers a high-scoring split at the end of the paragraph.
2. **Time skips (`score = 7`)**: Paragraph `i+1` starting with temporal indicators (e.g. `The next day`, `A month later`, `Several hours later`) signals a scene change.
3. **Location changes (`score = 6`)**: Paragraph `i+1` starting with locational shifts (e.g. `Inside the academy`, `Back in the cave`, `Deep within`) suggests spatial movement.
4. **Dialogue shifts (`score = 5`)**: A transition between spoken speech and narrative text (e.g. paragraph `i` has double quotes while paragraph `i+1` does not, or vice versa) suggests conversation boundaries.
5. **Monologues (`score = 4`)**: Paragraph `i+1` starting with reflection indicators (e.g. `Fang Yuan thought`, `Sighing in his heart`) shifts the scene focus to internal thoughts.

---

## 3. Sliding Target Window Algorithm

To balance context size and density, we process boundaries using window word count limits:

- **`MIN_CHUNK_WORDS = 200`**: Do not split if the current chunk buffer has fewer than 200 words (except at the chapter end).
- **`TARGET_CHUNK_WORDS = 500`**: Once the buffer exceeds 500 words, split at the first encountered moderate boundary (`score >= 5`).
- **`MAX_CHUNK_WORDS = 1000`**: If the buffer exceeds 1,000 words without a split, identify the highest scoring boundary gap within the window range `[start_index, current_index - 1]`. Split there to satisfy word limits while minimizing narrative disruption. If all gap scores are 0, split at the last boundary (`current_index - 1`) to maximize chunk capacity.

---

## 4. Chunk Classification & Hash Heuristics

### Chunk Type Heuristics
- **`battle`**: Content contains $\ge 3$ occurrences of combat keywords (such as `activated`, `clashed`, `battle`, `gu insect`).
- **`dialogue`**: Dialogue quotes (`"` or `“`) are found in $> 50\%$ of the paragraphs in the chunk.
- **`monologue`**: Reflection/thought indicators are found in $> 50\%$ of the paragraphs in the chunk.
- **`scene`**: Contains an explicit scene break indicator on a line by itself.
- **`description`**: Contains exactly 0 dialogues and monologue markers, suggesting scenery/system explanations.
- **`mixed`**: Default fallback type.

### Token Estimation
Token counts are computed using the formula:
$\text{estimated\_tokens} = \max(1, \text{words} \times 1.33 + \text{non-ASCII characters})$
This handles standard English prose scaling (1.33 tokens per word) and counts individual non-ASCII/Chinese characters as 1 token each.

### Stable Content Hash
Each chunk contains a deterministic `content_hash` matching the format `sha256:<lowercase_hex_digest>` computed using the SHA-256 algorithm on the preprocessed content. This allows downstream caching (for summaries, vector embeddings, and semantic lookups).

---

## 5. Quality Validation Strategy

Before writing to disk, the runner script enforces strict validation checks:
- **Empty Chunks check**: Asserts no chunk has empty text.
- **Ordering checks**: Asserts chunk index sequences are correct.
- **Navigation Pointers checks**:
  - `orphan_chunks`: Detects and flags chunks that are disconnected from the main chain.
  - `broken_navigation_links`: Flags pointers referencing non-existent IDs.
- **Paragraph Coverage assertion**: Mathematically reconstructs the original chapters by joining chunks, proving no paragraph was duplicated, omitted, or shifted.

---

## 6. Versioning & Maintenance

To support long-term maintainability and traceability of cache objects, the output schema contains explicit versioning metadata:
- **`chunking_version`**: Recorded inside `chunking_metadata` (current: `"1.0.0"`). This tracks the version of the chunking algorithm structure and schema model.
- **`rule_set`**: Recorded inside the `configuration` block of `chunking_metadata` (current: `"v1.0.0"`). This tracks the exact version of regular expression patterns and heuristic scores used during segment boundary generation.


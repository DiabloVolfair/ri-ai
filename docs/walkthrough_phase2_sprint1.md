# Phase 2 - Sprint 2.1: Knowledge Cleaning Pipeline Walkthrough

This document describes the design, architecture, and cleaning strategy of the Preprocessing Module developed for RI-AI in Phase 2 Sprint 2.1.

---

## Pipeline Architecture

The Knowledge Cleaning Pipeline is the first step of Phase 2 (Knowledge Processing). It operates as a modular stage between raw chapter extraction and semantic chunking. 

```mermaid
graph TD
    A[ReverendInsanity.epub] -->|1. EPUB Parser| B[data/chapters.json]
    B -->|2. KnowledgeCleaner CLI| C[scripts/clean_book.py]
    C -->|3. Text & Whitespace Preprocessing| D[backend/preprocessing/cleaner.py]
    D -->|4. Metadata & History Update| E[data/cleaned_chapters.json]
```

### Flow description:
1. **Source Data Load**: The CLI script reads `data/chapters.json` which contains the schema output of the extraction stage.
2. **Preprocessing execution**: The `KnowledgeCleaner` class coordinates processing, targeting only the `clean_content` field.
3. **Save and Metadata Update**: The clean dataset is saved to `data/cleaned_chapters.json`, updating word counts, character counts, and global validation metrics. It also records the run in the root-level `processing_history` track.

---

## Cleaning Strategy

The cleaning pipeline uses simple, robust, and reusable helper functions located in [cleaner.py](file:///d:/RI-AI/ri-ai/backend/preprocessing/cleaner.py):

### 1. Newline Normalization
All line endings (such as Windows `\r\n` or Mac `\r`) are standardized to standard Unix `\n` line feeds via `normalize_newlines()`. This ensures consistent string matches and regex operations regardless of the platform running the pipeline.

### 2. Corrupted and Invisible Character Removal
We strip non-printing formatting characters and control elements that commonly slip in from HTML rendering engines or EPUB editors. Specifically, `remove_corrupted_characters()` targets and filters:
- **Zero-Width Characters**: `\u200b` (zero-width space), `\u200c` / `\u200d` (zero-width joiners), `\u200e` / `\u200f` (direction marks).
- **Soft Hyphens**: `\xad`, ensuring words split across lines in original print layouts are properly healed and concatenated.
- **Corrupted Spaces**: Non-breaking spaces (`\xa0`), narrow no-break spaces (`\u202f`), thin spaces (`\u2009`), and ideographic full-width spaces (`\u3000`) are mapped to standard ASCII spaces (` `).

### 3. Whitespace and Blank Line Normalization
`normalize_whitespace()` cleans spacing within paragraphs while preserving structural boundaries:
- Splits content into paragraphs by checking for any blank lines (`\n\s*\n`).
- Standardizes consecutive internal horizontal spaces or tabs to a single space.
- Strips leading and trailing spaces from each individual paragraph.
- Re-joins paragraphs using exactly `\n\n`, which collapses multiple blank lines into a single blank line.

### 4. Preservation Scope
- **Chapter Titles**: The `title` field remains untouched.
- **Raw Text**: The `raw_text` field remains completely unmodified to preserve the original extracted state.

---

## Preserving Semantic Meaning

To ensure the knowledge base is perfectly optimized for future AI retrieval and reasoning phases, the cleaning strategy is built on a "do no harm" philosophy:

1. **Punctuation Integrity**: Standard Unicode punctuation, smart/curly quotation marks (`“`, `”`, `‘`, `’`), em dashes (`—`), and horizontal ellipses (`…`) are **preserved exactly as they are** instead of being converted to ASCII. This prevents word-splitting errors, honors the author's narrative style, and allows modern LLM tokenizers (which support these Unicode characters natively) to represent the text accurately.
2. **Strict Content Preservation**: The pipeline never summarizes, trims words, deletes sentences, or alters spelling.
3. **Accurate Metrics**: The word and character counts are recalculated post-cleaning to reflect the removal of hidden control characters or spaces, ensuring perfect synchronization between text fields and metrics.

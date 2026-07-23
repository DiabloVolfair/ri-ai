# Phase 2 - Sprint 2.4: RAG Answer Generation Engine Walkthrough

This document describes the design, implementation, prompting strategy, and verification results of the RAG Answer Generation Engine in Phase 2 Sprint 2.4.

---

## 1. Engine Architecture

The generation engine links our local vector similarity search retrieval with the Groq Cloud LLM API to produce grounded natural-language answers with inline citations.

```
  +------------------+
  |  User Question   +---------------------------------------+
  +--------+---------+                                       |
           | (scripts/ask_book.py)                           |
           v                                                 |
  +--------+---------+                                       |
  |    Retriever     | (reads data/faiss_index.bin)          |
  +--------+---------+                                       |
           | (retrieves top-K chunks)                        |
           v                                                 |
  +--------+---------+                                       |
  |  PromptBuilder   | <-------------------------------------+
  +--------+---------+ (compiles grounded context template)
           |
           v
  +--------+---------+
  |   GroqProvider   | (submits prompt with temperature=0.0)
  +--------+---------+
           | (HTTP POST /openai/v1/chat/completions)
           v
  +--------+---------+
  |  Grounded Answer | (outputs answer + sources table)
  +------------------+
```

### Module Breakdown:
* **`backend/generation/config.py`**: Declares default parameters (model name, max tokens, temperature=0.0 for strict grounding, default K=5 context chunks).
* **`backend/generation/llm_provider.py`**: Defines the abstract `LLMProvider` interface to ensure provider pluggability.
* **`backend/generation/groq_provider.py`**: Implements `LLMProvider` using the official `groq` SDK, loading the `GROQ_API_KEY` from the environment.
* **`backend/generation/prompt_builder.py`**: Constructs system and user prompts. Formats each source block with `chunk_id`, chapter, and `book_id`, and instructs the model to answer strictly using the context or fallback to `"I could not find this in the book"`.
* **`backend/generation/rag_engine.py`**: Orchestrates the RAG flow: retrieves documents -> builds grounded prompt -> queries LLM -> returns results.
* **`scripts/ask_book.py`**: CLI client that loads `.env`, instantiates the RAG components, runs the query, and prints a styled answer box and context sources table.
* **`scripts/test_rag_integrity.py`**: Automation script executing mock tests to validate the engine flow, prompt compiler, and missing key error handling.

---

## 2. API Key Security & Dotenv Configuration

* **Dotenv Configuration**: Added `python-dotenv` to support loading environment parameters from local, untracked `.env` files.
* **Security Action**: Reverted the accidental addition of `GROQ_API_KEY` in `.gitignore` to prevent leaking credentials. Added a secure placeholder [.env.example](file:///d:/RI-AI/ri-ai/.env.example) at the project root:
  ```env
  # Groq API Configuration
  GROQ_API_KEY=your_groq_api_key_here
  ```
* **Active key storage**: Placed the active credentials inside the local, untracked [.env](file:///d:/RI-AI/ri-ai/.env) file which is ignored by `.gitignore`.

---

## 3. Verification & Execution Results

### A. Programmatic Integrity Verification
An automated test script was created to test prompt compiling, pipeline routing, and credentials checking.
```powershell
python scripts/test_rag_integrity.py
```
**Execution Output:**
```
=== RAG Answer Generation Engine Integrity Tests ===
Running PromptBuilder tests...
[PASS] PromptBuilder tests passed.

Running RAGEngine pipeline tests...
[PASS] RAGEngine pipeline tests passed.

Running GroqProvider API key checking tests...
[PASS] GroqProvider raised RuntimeError as expected for missing key.

All RAG integrity tests PASSED successfully!
```

### B. End-to-End CLI Invocation
The CLI tool was executed against the Groq Cloud API:
```powershell
python scripts/ask_book.py --question "What is the Spring Autumn Cicada?"
```
**Execution Output:**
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
*Note: The answer generated by llama-3.3-70b-versatile is strictly grounded in the provided book chunks and includes inline citations referencing the matching chunk IDs.*

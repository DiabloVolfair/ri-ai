# Answer Quality Overhaul Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make LoreForge's answers measurably better by adding a scored test set, re-chunking to fit the embedding model, hybrid search with re-ranking, a looser grounded prompt, caching, rate-limit fallback, and question planning for broad questions.

**Architecture:** The existing pipeline (extract → clean → chunk → embed → FAISS → Groq) stays. Chunking is retuned and gains a merge pass and context headers. `Retriever` becomes hybrid: FAISS + BM25 candidates, fused with RRF, re-ranked by a cross-encoder, with an optional `max_chapter` filter. `RAGEngine` gains a cache, a router/planner on the 8B model, and a fallback chain on rate limits. A separate evaluation package scores every step against a fixed question set.

**Tech Stack:** Python 3.12, FAISS, sentence-transformers (`BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-base`), `rank_bm25`, Groq SDK (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`), FastAPI, SQLite (stdlib), pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-answer-quality-design.md`

## Global Constraints

- Work on branch `feature/answer-quality`, never directly on `main`.
- Python 3.12 virtualenv at `ri-ai/.venv` (system Python is 3.14; do not use it). Lines ≤ 100 chars, PEP8, per `docs/CODING_STANDARDS.md`.
- New tests are pytest files in `ri-ai/tests/`; run from `ri-ai/` with `python -m pytest tests -v`. The existing `scripts/test_*.py` must keep passing.
- Local dev uses CUDA PyTorch; `requirements.txt` and `Dockerfile.backend` keep the **CPU** build.
- Every embedded text (header + chunk) must fit in **512 tokens**.
- The final answer always uses `llama-3.3-70b-versatile`, **at most 1 call per question**. Routing, planning, grading and fallback use `llama-3.1-8b-instant`.
- Grounding rules stay: answer only from the passages, cite as `[chunk_id]`. The exact fallback sentence `I could not find this in the book` is used only when nothing relevant was found.
- Chunks are never merged across chapters.
- `/ask` stays backward-compatible: `top_k` (1–20) is still accepted and caps the passages sent to the LLM after re-ranking; default 8.
- Evaluation uses `GROQ_EVAL_API_KEY` (falls back to `GROQ_API_KEY`). Total evaluation budget: **$2–3**; every full run prints its cost and a running total.
- Step gate: a step (A, then B) wins if answer correctness rises by **≥ 2 questions overall** and no category loses **more than 1**; re-run borderline results once.

## Review Focus

1. **A single paragraph longer than the max chunk size** (wall-of-text chapters): it must be split at sentence boundaries so no chunk exceeds the size limit (Task 4).
2. **Questions with no usable keywords** (`"???"`, only stopwords, non-Latin characters): BM25 returns nothing, and search must fall back to vector results without crashing (Task 6).
3. **`max_chapter` leaves fewer candidates than `top_k`, or is past the last chapter**: return what exists (past the end behaves like `None`), never error (Task 6).
4. **The 8B router/planner is itself rate-limited**: skip planning and answer by the simple path instead of failing (Task 11).
5. **The same question with different casing/spacing/trailing `?`** should hit the cache, and **answers cached before an index rebuild must not be served after it** (Task 8).

---

### Task 1: Environment, pytest scaffold, and evaluation scoring functions

**Files:**
- Create: `requirements-dev.txt`, `tests/conftest.py`, `backend/evaluation/__init__.py`, `backend/evaluation/dataset.py`, `backend/evaluation/metrics.py`
- Test: `tests/test_eval_metrics.py`

**Interfaces:**
- Produces:
  - `EvalQuestion` dataclass: `id: str, question: str, category: str, reference_answer: str, expected_chapters: list[int], arcs: dict[str, list[int]] | None, pending_full_book: bool`
  - `load_questions(path: str) -> list[EvalQuestion]` (raises `ValueError` naming the question id on a missing field or an unknown category)
  - `CATEGORIES = ("exact_name", "character", "event", "broad", "not_in_book")`
  - `search_hit(q: EvalQuestion, retrieved_chapters: list[int]) -> bool`
  - `coverage(q: EvalQuestion, retrieved_chapters: list[int]) -> float`: the share of `arcs` with at least one retrieved chapter; falls back to the share of `expected_chapters` when `arcs` is None
  - `refusal_correct(q: EvalQuestion, answer: str) -> bool`
  - `FALLBACK_SENTENCE = "I could not find this in the book"`, defined in `backend/generation/config.py`; `metrics.py` imports it from there

- [ ] **Step 1: Set up the environment**

```bash
git checkout -b feature/answer-quality
uv venv --python 3.12 .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt -r requirements-dev.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Installing CUDA torch first means `requirements.txt` sees torch as already satisfied and leaves it. `requirements.txt` itself is unchanged, so Docker keeps the CPU build. `requirements-dev.txt` = `pytest>=8`. Document these commands in `README.md` in Task 10. `tests/conftest.py` adds the `ri-ai` root to `sys.path`.
Expected: prints `NVIDIA GeForce RTX 4050 Laptop GPU`.

- [ ] **Step 2: Write failing tests**

```python
def test_search_hit_true_when_any_expected_chapter_retrieved():
    q = make_q(expected_chapters=[12, 40])
    assert search_hit(q, [3, 40, 99]) is True
    assert search_hit(q, [3, 99]) is False

def test_coverage_uses_arcs_when_present():
    q = make_q(category="broad", expected_chapters=[5, 300, 900],
               arcs={"early": [5], "mid": [300], "late": [900]})
    assert coverage(q, [5, 300]) == pytest.approx(2 / 3)

def test_coverage_falls_back_to_chapters():
    assert coverage(make_q(expected_chapters=[1, 2]), [2]) == 0.5

def test_refusal_correct_for_not_in_book():
    q = make_q(category="not_in_book")
    assert refusal_correct(q, "I could not find this in the book")
    assert not refusal_correct(q, "Fang Yuan did it [RI-0001-001]")

def test_refusal_correct_for_answerable():
    q = make_q(category="character")
    assert refusal_correct(q, "He is ... [RI-0001-001]")
    assert not refusal_correct(q, "I could not find this in the book.")

def test_load_questions_rejects_unknown_category(tmp_path):
    p = tmp_path / "q.json"; p.write_text('[{"id":"q1","question":"x","category":"bogus",'
        '"reference_answer":"","expected_chapters":[]}]')
    with pytest.raises(ValueError, match="q1"):
        load_questions(str(p))
```

`make_q(**kw)` is a test helper with defaults. Refusal matching ignores case, surrounding whitespace and a trailing period.

- [ ] **Step 3: Run, expect FAIL** with: `python -m pytest tests/test_eval_metrics.py -v` → import errors.
- [ ] **Step 4: Implement `dataset.py` and `metrics.py`** to the interfaces above.
- [ ] **Step 5: Run, expect PASS.** Also run `python scripts/test_rag_integrity.py` → still passes.
- [ ] **Step 6: Commit** `feat: add evaluation dataset loader and scoring metrics`

---

### Task 2: Draft the test set (owner fills the answers)

**Files:**
- Create: `data/eval/questions.json`, `data/eval/README.md`
- Test: `tests/test_eval_questions_file.py`

**Interfaces:**
- Consumes: `load_questions`, `CATEGORIES` (Task 1)
- Produces: `data/eval/questions.json`, about 30 entries

- [ ] **Step 1: Draft questions from the actual text.** Sample chunks across chapters 1–2237 and write questions whose answers appear in them, so `expected_chapters` is known. Mix: 6 `exact_name`, 7 `character`, 7 `event`, 6 `broad` (each with `arcs`, at least 3 arcs spread across the book), 4 `not_in_book`. Leave `reference_answer` as `"TODO-owner"` for anything Claude can't confirm from the passage. Add a few questions about the ending with `pending_full_book: true`.
- [ ] **Step 2: Write the test**

```python
def test_questions_file_is_valid_and_balanced():
    qs = load_questions("data/eval/questions.json")
    assert 25 <= len(qs) <= 40
    counts = Counter(q.category for q in qs)
    assert all(counts[c] >= 4 for c in CATEGORIES)
    assert all(q.arcs for q in qs if q.category == "broad")
```

- [ ] **Step 3: Run, expect PASS.**
- [ ] **Step 4: Commit** `feat: draft evaluation question set`
- [ ] **Step 5: OWNER GATE.** The owner reviews every question, fills or corrects `reference_answer` and `expected_chapters`, and removes `"TODO-owner"`. Add a test asserting no `"TODO-owner"` remains in non-pending entries; it must pass before Task 3's baseline run.

---

### Task 3: Evaluation runner with cost tracking, then baseline

**Files:**
- Create: `backend/evaluation/runner.py`, `backend/evaluation/grader.py`, `backend/evaluation/config.py`, `scripts/eval_answers.py`
- Modify: `backend/generation/groq_provider.py` (record usage), `.env.example` (add `GROQ_EVAL_API_KEY`), `.gitignore` (add `data/eval/runs/`)
- Test: `tests/test_eval_runner.py`

**Interfaces:**
- Consumes: Task 1 functions; `Retriever.retrieve(query, top_k)`; `RAGEngine.answer_question(question, top_k)`
- Produces:
  - `GroqProvider.last_usage: dict | None` (`{"prompt_tokens": int, "completion_tokens": int, "model": str}`), set after each `generate`
  - `PRICES_PER_M = {"llama-3.3-70b-versatile": (0.59, 0.79), "llama-3.1-8b-instant": (0.05, 0.08)}` (input, output USD per 1M tokens; comment: verify on Groq's pricing page)
  - `grade_answer(llm: LLMProvider, q: EvalQuestion, answer: str) -> bool` (8B; prompt asks for `CORRECT`/`INCORRECT` given the reference answer; parses the first word)
  - `run_eval(questions, retriever, engine | None, grader_llm | None, mode: Literal["search", "full"]) -> dict`: per-question rows plus per-category summary `{search_hit_rate, mean_coverage, refusal_accuracy, answer_correct}`, and `cost_usd`
  - CLI: `python scripts/eval_answers.py --mode search|full --label <name>` writes `data/eval/runs/<timestamp>_<label>.json`, prints a category table, this run's cost, and the running total cost across all saved runs

- [ ] **Step 1: Write failing tests** using a fake retriever/engine/LLM (no network):

```python
def test_search_mode_makes_no_llm_calls():
    result = run_eval(qs, FakeRetriever(chapters=[12]), None, None, mode="search")
    assert result["cost_usd"] == 0
    assert result["summary"]["character"]["search_hit_rate"] == 1.0

def test_pending_full_book_questions_are_skipped():
    result = run_eval(qs_with_pending, FakeRetriever(), None, None, mode="search")
    assert all(not r["pending_full_book"] for r in result["rows"])

def test_full_mode_sums_cost_from_usage():
    engine = FakeEngine(usage={"prompt_tokens": 1_000_000, "completion_tokens": 0,
                               "model": "llama-3.3-70b-versatile"})
    result = run_eval([one_q], FakeRetriever(), engine, FakeGrader("CORRECT"), mode="full")
    assert result["cost_usd"] == pytest.approx(0.59, rel=0.01)

def test_grade_answer_parses_verdict():
    assert grade_answer(FakeLLM("CORRECT - matches"), q, "x") is True
    assert grade_answer(FakeLLM("incorrect"), q, "x") is False
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** the runner, grader, CLI, and `last_usage` from `chat_completion.usage`.
- [ ] **Step 4: Run tests, expect PASS.**
- [ ] **Step 5: Rebuild the current index on the GPU** (the index files are not in `data/`): `python scripts/embed_book.py && python scripts/build_index.py`. Expected: finishes in under ~15 min; `data/faiss_index.bin` exists.
- [ ] **Step 6: Baseline**: `python scripts/eval_answers.py --mode search --label baseline` then `--mode full --label baseline`. Expected: both run files are saved; cost is printed (well under $0.50).
- [ ] **Step 7: Commit** `feat: add evaluation runner with cost tracking` (run JSONs are gitignored; paste the baseline table into the commit body).

---

### Task 4: Re-chunk to fit 512 tokens, with tiny-chunk merge and long-paragraph split

**Files:**
- Modify: `backend/chunking/config.py`, `backend/chunking/semantic_chunker.py`, `scripts/chunk_book.py`
- Test: `tests/test_chunking_sizes.py`

**Interfaces:**
- Produces:
  - Config: `MIN_CHUNK_WORDS = 150`, `TARGET_CHUNK_WORDS = 300`, `MAX_CHUNK_WORDS = 350`, `TINY_CHUNK_WORDS = 100`, `RULE_SET_VERSION = "v2.0.0"`
  - `split_long_paragraph(paragraph: str, max_words: int) -> list[str]` (sentence boundaries; hard-split by words only if one sentence exceeds `max_words`)
  - `merge_tiny_chunks(chunks: list[Chunk], min_words: int) -> list[Chunk]` (same chapter only: merge into the previous chunk, or the next one if it's the first; re-index `chunk_index`/`chunk_id`, recompute hash, type, word count and token estimate)
  - Chunk IDs keep the format `RI-{chapter:04d}-{index:03d}`

- [ ] **Step 1: Write failing tests**

```python
def test_no_chunk_exceeds_max_words_even_with_giant_paragraph():
    text = " ".join(["Fang Yuan walked."] * 400)          # one 1,200-word paragraph
    chunks = RuleBasedSemanticChunker().chunk_chapter(1, "T", text, "f.epub")
    assert all(c.metadata.word_count <= 350 for c in chunks)

def test_tiny_chunk_merges_within_chapter_only():
    merged = merge_tiny_chunks([mk(1, 1, 300), mk(1, 2, 13), mk(2, 1, 40), mk(2, 2, 300)], 100)
    assert [(c.chapter_number, c.metadata.word_count) for c in merged] == [(1, 313), (2, 340)]
    assert [c.chunk_id for c in merged] == ["RI-0001-001", "RI-0002-001"]

def test_single_tiny_chunk_chapter_is_kept():
    assert len(merge_tiny_chunks([mk(5, 1, 20)], 100)) == 1
```

`mk(chapter, index, words)` is a test helper building a `Chunk`.

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** In `chunk_chapter`, pre-split paragraphs longer than `MAX_CHUNK_WORDS` with `split_long_paragraph`. In `scripts/chunk_book.py`, apply `merge_tiny_chunks` per chapter *before* the global previous/next linking.
- [ ] **Step 4: Run tests, expect PASS.**
- [ ] **Step 5: Re-chunk the book**: `python scripts/chunk_book.py`. Expected: the validation passes; print the word-count distribution (max ≤ 350; chunks under 100 words appear only in single-chunk chapters).
- [ ] **Step 6: Commit** `feat: re-chunk to fit embedding window, merge tiny chunks`

---

### Task 5: Context headers with character names

**Files:**
- Create: `backend/chunking/headers.py`, `data/characters_seed.txt`
- Modify: `scripts/chunk_book.py` (store `embed_text` on each chunk), `backend/embeddings/embedding_engine.py` (embed `c.get("embed_text", c["content"])`)
- Test: `tests/test_headers.py`

**Interfaces:**
- Consumes: chunks from Task 4
- Produces:
  - `build_character_lexicon(texts: Iterable[str], seed_names: list[str], min_count: int = 30) -> set[str]`: the seed names plus capitalised multi-word names (2–3 tokens) seen ≥ `min_count` times. Leading sentence-start words and stop-names (e.g. "The", "But") are excluded.
  - `characters_in(text: str, lexicon: set[str], limit: int = 5) -> list[str]`, ordered by frequency in the text
  - `build_header(chapter_title: str, names: list[str]) -> str` → `"<chapter_title>. Characters: A, B."` (omit the `Characters:` part when empty)
  - Each chunk dict gains `"embed_text": header + "\n\n" + content`; `"content"` is unchanged (it's what gets displayed).

- [ ] **Step 1: Seed list.** About 40 major names (Fang Yuan, Fang Zheng, Bai Ning Bing, Spring Autumn Cicada, …), one per line. The owner may extend it.
- [ ] **Step 2: Write failing tests**

```python
def test_header_lists_present_characters():
    lex = {"Fang Yuan", "Bai Ning Bing"}
    names = characters_in("Fang Yuan looked at Bai Ning Bing. Fang Yuan smiled.", lex)
    assert names == ["Fang Yuan", "Bai Ning Bing"]
    assert build_header("Chapter 3: X", names) == "Chapter 3: X. Characters: Fang Yuan, Bai Ning Bing."

def test_header_without_characters():
    assert build_header("Chapter 3: X", []) == "Chapter 3: X."

def test_lexicon_ignores_sentence_starts():
    lex = build_character_lexicon(["The Gu flew. The Gu died."] * 50, [], min_count=30)
    assert "The Gu" not in lex
```

- [ ] **Step 3: Run, expect FAIL.**
- [ ] **Step 4: Implement**, then re-run `python scripts/chunk_book.py`.
- [ ] **Step 5: Token-fit check.** Add a `--check-tokens` flag to `scripts/embed_book.py` that loads the bge tokenizer and reports how many `embed_text` values exceed 512 tokens. Expected: 0. If not, lower `MAX_CHUNK_WORDS` by 25 and repeat Task 4 Step 5.
- [ ] **Step 6: Run tests, expect PASS. Commit** `feat: add character context headers to embedded text`

---

### Task 6: Hybrid search (BM25 + FAISS + RRF) with a chapter filter

**Files:**
- Create: `backend/retrieval/bm25_index.py`, `backend/retrieval/fusion.py`
- Modify: `backend/retrieval/index_builder.py` (also build and save BM25), `backend/retrieval/retriever.py`, `backend/retrieval/config.py`, `requirements.txt` (+ `rank_bm25>=0.2.2`)
- Test: `tests/test_hybrid_retrieval.py`

**Interfaces:**
- Produces:
  - `tokenize(text: str) -> list[str]` (lowercase, `\w+` with Unicode, drop English stopwords)
  - `BM25Index.build(chunk_ids: list[str], texts: list[str]) -> BM25Index`; `.save(path)`; `BM25Index.load(path)`; `.search(query: str, k: int) -> list[tuple[str, float]]` (returns `[]` when the query has no tokens)
  - `rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]`
  - Config: `DEFAULT_BM25_PATH = data/bm25_index.pkl`, `CANDIDATES_PER_SOURCE = 30`
  - `Retriever.candidates(query: str, max_chapter: int | None = None) -> list[dict]`: fused candidates in the existing result-dict shape, filtered by `chunk["chapter_number"] <= max_chapter`. With a filter, FAISS searches the whole index (`k = ntotal`) before taking the top 30 that pass.
  - `Retriever.retrieve(query, top_k=DEFAULT_K, max_chapter=None)` keeps its return shape (re-ranking is added in Task 7)

- [ ] **Step 1: Write failing tests** with a tiny in-memory corpus and a fake embedding provider:

```python
def test_rrf_prefers_items_ranked_by_both():
    assert rrf_fuse([["a", "b", "c"], ["b", "d"]])[0] == "b"

def test_bm25_finds_exact_name():
    idx = BM25Index.build(["c1", "c2"], ["Spring Autumn Cicada rewinds time", "a quiet valley"])
    assert idx.search("spring autumn cicada", 1)[0][0] == "c1"

def test_query_without_keywords_falls_back_to_vector():
    r = make_retriever()
    assert len(r.retrieve("???", top_k=2)) == 2

def test_max_chapter_filters_and_tolerates_few_results():
    r = make_retriever()  # chunks in chapters 1, 2, 50
    assert {c["metadata"]["chapter_number"] for c in r.retrieve("x", 5, max_chapter=2)} <= {1, 2}
    assert len(r.retrieve("x", 5, max_chapter=1)) == 1
    assert len(r.retrieve("x", 5, max_chapter=99_999)) == len(r.retrieve("x", 5))
```

(The result dict's metadata should include `chapter_number`, copied from the chunk so callers have it.)

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** BM25 is built over `embed_text` (header included) at `build_index.py` time.
- [ ] **Step 4: Run tests, expect PASS**, plus `python scripts/test_retrieval_integrity.py`.
- [ ] **Step 5: Commit** `feat: hybrid BM25 + vector retrieval with chapter filter`

---

### Task 7: Cross-encoder re-ranker

**Files:**
- Create: `backend/retrieval/reranker.py`
- Modify: `backend/retrieval/retriever.py`, `backend/retrieval/config.py`, `backend/api/main.py` (load the re-ranker at startup)
- Test: `tests/test_reranker.py`

**Interfaces:**
- Consumes: `Retriever.candidates` (Task 6)
- Produces:
  - `Reranker` protocol: `rerank(query: str, candidates: list[dict], top_n: int) -> list[dict]` (sets `score` to the re-rank score, descending)
  - `CrossEncoderReranker(model_name=RERANKER_MODEL, device="auto")`; config `RERANKER_MODEL = "BAAI/bge-reranker-base"`
  - `Retriever(provider, ..., reranker: Reranker | None = None)`; `retrieve` = `candidates` → `rerank(top_n=top_k)`, or the fused order if `reranker` is None

- [ ] **Step 1: Write failing tests** with a fake reranker that scores by keyword overlap: `retrieve` returns exactly `top_k` items in the reranker's order; with `reranker=None` the fused order is kept.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**, scoring against the candidate's `embed_text`.
- [ ] **Step 4: Run tests, expect PASS.**
- [ ] **Step 5: CPU latency check**: `CUDA_VISIBLE_DEVICES= python scripts/query_test.py` with timing on 10 queries. Expected: median search + re-rank < 3 s. If not, set `CANDIDATES_PER_SOURCE = 20` and re-check; record the result in the commit message.
- [ ] **Step 6: Commit** `feat: add cross-encoder re-ranking`

---

### Task 8: Prompt, `top_k` semantics, and answer cache

**Files:**
- Create: `backend/generation/answer_cache.py`
- Modify: `backend/generation/prompt_builder.py`, `backend/generation/rag_engine.py`, `backend/generation/config.py`, `backend/api/schemas.py` (default `top_k` 8), `.gitignore` (`data/answer_cache.sqlite`)
- Test: `tests/test_prompt_and_cache.py`

**Interfaces:**
- Produces:
  - `PIPELINE_VERSION: str` in `generation/config.py`, built from `RULE_SET_VERSION`, the index build time (read from the index metadata) and `PROMPT_VERSION = "2"`
  - `AnswerCache(path: str)`: `.get(question, max_chapter, top_k) -> dict | None`; `.put(question, max_chapter, top_k, response: dict)`. The key is sha256 of `normalize(question)|max_chapter|top_k|PIPELINE_VERSION`, where `normalize` lowercases, collapses whitespace and strips trailing `?!.`
  - `RAGEngine(retriever, llm_provider, cache: AnswerCache | None = None, ...)`; `answer_question(question, top_k=8, max_chapter=None) -> dict` (same keys as today, plus `"degraded": bool` and `"cached": bool`)

- [ ] **Step 1: Write failing tests**

```python
def test_prompt_allows_partial_answers_and_keeps_grounding():
    p = PromptBuilder().build([chunk], "q")
    assert "only when none of the passages" in p
    assert "[chunk_id]" in p or "[RI-" in p
    assert "in doubt" not in p

def test_cache_normalizes_question():
    c = AnswerCache(tmp_db); c.put("Who is Fang Yuan?", None, 8, {"answer": "x"})
    assert c.get("  who is fang yuan ", None, 8) == {"answer": "x"}

def test_cache_misses_after_version_change(monkeypatch):
    c = AnswerCache(tmp_db); c.put("q", None, 8, {"answer": "x"})
    monkeypatch.setattr(config, "PIPELINE_VERSION", "other")
    assert c.get("q", None, 8) is None

def test_engine_uses_cache_and_skips_llm():
    llm = CountingLLM(); eng = RAGEngine(FakeRetriever(), llm, cache=AnswerCache(tmp_db))
    eng.answer_question("q"); r = eng.answer_question("q")
    assert llm.calls == 1 and r["cached"] is True
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** The new prompt rule 2 says: answer what the passages support; if they only cover part of the question, say which part is missing; reply with exactly `I could not find this in the book` only when none of the passages is relevant. Add: name characters explicitly rather than using pronouns. Use `FALLBACK_SENTENCE` from `backend.generation.config`. `AnswerCache` reads `config.PIPELINE_VERSION` at call time (not at import), so the version test works. Only non-degraded answers are cached.
- [ ] **Step 4: Run tests, expect PASS**, plus `python scripts/test_rag_integrity.py` and `python scripts/test_api_endpoints.py` (update their mocks for the new keys if needed).
- [ ] **Step 5: Commit** `feat: partial-answer prompt, answer cache, top_k default 8`

---

### Task 9: Rate-limit fallback and graceful errors

**Files:**
- Modify: `backend/generation/llm_provider.py`, `backend/generation/groq_provider.py`, `backend/generation/rag_engine.py`, `backend/api/routes.py`, `backend/api/schemas.py`, `backend/api/main.py`
- Test: `tests/test_rate_limit.py`

**Interfaces:**
- Produces:
  - `class RateLimitedError(Exception)` in `llm_provider.py`; `GroqProvider.generate` raises it on `groq.RateLimitError` (other errors stay `RuntimeError`)
  - `RAGEngine(..., fallback_llm: LLMProvider | None = None, retry_delay_s: float = 2.0)`: on `RateLimitedError` it retries once after `retry_delay_s`, then calls `fallback_llm` and sets `degraded=True`; if that also raises `RateLimitedError`, it raises `ServiceBusyError`
  - `class ServiceBusyError(Exception)` in `rag_engine.py`
  - `AskResponse.degraded: bool = False`
  - `/ask` returns HTTP **503** with `detail = "LoreForge is busy right now. Please try again in a minute."` on `ServiceBusyError`
  - `main.py` creates `fallback_llm = GroqProvider(model_name="llama-3.1-8b-instant")` and the `AnswerCache`

- [ ] **Step 1: Write failing tests** with fakes (`retry_delay_s=0`):

```python
def test_retry_then_success_not_degraded(): ...      # primary: [429, "ok"] → degraded False
def test_fallback_marks_degraded(): ...              # primary: [429, 429], fallback "ok" → degraded True
def test_all_limited_raises_busy(): ...              # → ServiceBusyError
def test_api_returns_503_when_busy():
    app.state.rag_engine = BusyEngine()
    r = TestClient(app).post("/ask", json={"question": "q"})
    assert r.status_code == 503 and "try again" in r.json()["detail"]
```

The API test must not trigger the real lifespan (use `TestClient(app)` without a `with` block, as in `scripts/test_api_endpoints.py`).

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Commit** `feat: rate-limit retry, 8B fallback, 503 when busy`

---

### Task 10: Rebuild and gate Step A

**Files:**
- Modify: `README.md` (pipeline commands, GPU setup, new env vars), `docs/ROADMAP.md`

- [ ] **Step 1: Full rebuild on GPU**: `python scripts/chunk_book.py && python scripts/embed_book.py --check-tokens && python scripts/embed_book.py && python scripts/build_index.py`. Expected: 0 over-length texts; `bm25_index.pkl` and the FAISS files are written.
- [ ] **Step 2: Search-only tuning**: `python scripts/eval_answers.py --mode search --label A-tune-N`. Tune `CANDIDATES_PER_SOURCE`, RRF `k` and `top_k` using only these free runs. Expected: hit rate and broad coverage are at or above baseline.
- [ ] **Step 3: Full run**: `--mode full --label A`. Apply the gate from Global Constraints against `baseline`. If it fails, stop and report the category table to the owner before continuing.
- [ ] **Step 4: Docker check**: `docker compose build backend && docker compose up -d`, then `curl -s localhost:8000/health` → `{"status":"ok"}`, and one `/ask` returns an answer.
- [ ] **Step 5: Commit** `docs: update pipeline docs for hybrid retrieval` (include the A vs baseline table in the commit body).

---

### Task 11: Router and planner for broad questions (Step B)

**Files:**
- Create: `backend/generation/planner.py`
- Modify: `backend/generation/rag_engine.py`, `backend/api/main.py`
- Test: `tests/test_planner.py`

**Interfaces:**
- Consumes: `Retriever.candidates`, `Reranker.rerank` (Tasks 6–7); `RateLimitedError` (Task 9)
- Produces:
  - `QueryPlanner(llm: LLMProvider)` (8B): `.plan(question: str) -> list[str]`. It returns `[]` for simple questions, else 2–4 sub-queries. One LLM call; the prompt asks for JSON `{"broad": bool, "subqueries": [...]}`; invalid JSON → `[]`.
  - `RAGEngine(..., planner: QueryPlanner | None = None)`: when `plan()` returns sub-queries, gather `candidates` for the original question + each sub-query (passing `max_chapter`), de-duplicate by `chunk_id`, `rerank` all against the original question, `top_n = min(top_k + 2, 10)`. A `RateLimitedError` from the planner → treat as `[]`.
  - Result dict gains `"subqueries": list[str]`

- [ ] **Step 1: Write failing tests**

```python
def test_simple_question_skips_planning_path():
    eng = make_engine(planner=FakePlanner([]))
    assert eng.answer_question("Who is Bai Ning Bing?")["subqueries"] == []

def test_broad_question_merges_and_dedupes():
    eng = make_engine(planner=FakePlanner(["early rank", "late rank"]))
    r = eng.answer_question("How did Fang Yuan's rank change?", top_k=8)
    ids = [c["chunk_id"] for c in r["retrieved_chunks"]]
    assert len(ids) == len(set(ids)) <= 10

def test_planner_rate_limited_falls_back_to_simple():
    eng = make_engine(planner=QueryPlanner(RateLimitedLLM()))
    assert eng.answer_question("How did X change?")["subqueries"] == []

def test_planner_bad_json_returns_empty():
    assert QueryPlanner(FakeLLM("not json")).plan("x") == []

def test_exactly_one_primary_llm_call_per_question():
    primary = CountingLLM(); eng = make_engine(llm=primary, planner=FakePlanner(["a", "b"]))
    eng.answer_question("broad?"); assert primary.calls == 1
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**; wire `QueryPlanner(GroqProvider("llama-3.1-8b-instant"))` in `main.py`.
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Gate B**: `--mode search --label B-tune` then `--mode full --label B`. Gate against `A`; the `broad` category must improve. If it fails, report to the owner.
- [ ] **Step 6: Commit** `feat: plan broad questions into sub-queries` (B vs A table in the body).

---

### Task 12: Full-book readiness check

**Files:**
- Create: `backend/parser/validate.py`
- Modify: `scripts/extract_book.py` (run validation after extraction and fail loudly)
- Test: `tests/test_chapter_validation.py`

**Interfaces:**
- Produces: `validate_chapter_sequence(chapters: list[dict]) -> list[str]`, which returns a list of problems (empty = OK): duplicate numbers, gaps in the main-story numbering, non-increasing order. Side stories must be numbered after the last main chapter.

- [ ] **Step 1: Write failing tests**: `[1, 2, 3]` → `[]`; `[1, 3]` → one problem mentioning `2`; `[1, 2, 2]` → a duplicate problem.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement. Step 4: Run, expect PASS.**
- [ ] **Step 5: Run on the current EPUB**: `python scripts/extract_book.py`. Expected: no problems, last chapter 2237.
- [ ] **Step 6: Commit** `feat: validate chapter sequence on extraction`
- [ ] **Later (when the owner has a complete EPUB):** drop it into `data/`, run the full pipeline (Task 10 Step 1), clear `pending_full_book` on the ending questions once their answers are filled in, and re-run the full eval.

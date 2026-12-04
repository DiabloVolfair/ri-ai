# Answer Quality Overhaul: Design

**Date:** 2026-12-03
**Status:** Approved by owner (2026-12-04)
**Scope:** Retrieval and generation pipeline (`backend/retrieval`, `backend/generation`, `backend/embeddings`, `scripts/`), plus small API changes.

---

## 1. Intent and why

LoreForge is meant for **real Reverend Insanity readers**, of two kinds:

- **Finished readers.** There are fewer of them, but they are the regulars. They come back again and again *if the answers are what they wanted*. They ask detailed questions and questions that span the whole book.
- **Mid-read readers.** There are many of them and they are how the app grows. They ask about anything.

The app has to serve both from one interface. Today the answers are **shaky**. In testing, all four failure types below come up often, and they are frustrating:

1. **"Could not find this in the book"** even though the answer *is* in the book (search returned the wrong passages).
2. **Right topic, shallow or partial answer**, especially on broad questions ("how did X change over the novel").
3. **Confident but wrong**: passages mixed up, or pronouns resolved to the wrong character.
4. **Too many "could not find" fallbacks**: the prompt tells the model to refuse whenever it is "in doubt".

Finished readers will not come back while answers are shaky, whatever features are added. **Answer quality therefore comes before any new feature.**

## 2. Goals

- Measurably fewer failures of all four types, scored on a fixed test set before and after every change.
- Broad questions get answers drawn from across the book, not from one or two passages.
- Exact names and Gu/technique terms (e.g. "Spring Autumn Cicada") are found reliably.
- The app runs within the Groq free tier for early real usage, and keeps working (more slowly or with degraded quality, but not erroring) when limits are hit.
- Re-embedding and re-indexing are fast enough to iterate on locally (minutes, not hours).

## 3. Non-goals (this project)

- Spoiler-free mode / chapter-progress setting. It comes **next**, but the retriever built here must accept a `max_chapter` filter so it is cheap to add (see §6.3).
- A pre-built knowledge layer (chapter/arc summaries, character profiles, graphs). This was considered as Approach C and deferred.
- Conversation memory, user accounts, multi-book upload, streaming.
- Cloud deployment itself. This doc covers only the parts of rate-limit handling needed before deploying.

## 4. Anti-goals (failure even if it "works")

- **Answers get longer but not more correct.** Every change must win on the test set, not just feel better.
- **Hallucinations rise** because the refusal rule was loosened. The grounding rule (answer only from the passages, cite them) must stay.
- **Strangers see errors** when the daily Groq budget runs out.
- **A design that blocks spoiler control later.** For example, anything that mixes passages from different chapters into one unit that can no longer be filtered by chapter.

## 5. Constraints and current state

- **The corpus is incomplete (confirmed by the owner).** Both EPUBs, and all extracted data, end at *Chapter 2237: Heaven Path Master*, so the final part of the novel is missing. Finished readers asking about the ending get "could not find" no matter how good search is. See Step −1 (§6.0).
- **Data:** 2,237 chapters, about 4.65M words, **9,259 chunks** (median 525 words). About **400 chunks are under 100 words** (189 under 50), e.g. `RI-0025-004` is a 13-word line. These carry almost no meaning alone and add noise to search.
- **Chunks carry** `chapter_number`, `chapter_title`, `previous_chunk`/`next_chunk`, `chunk_type`. There is **no character list** per chunk.
- **Index files are not in the repo's `data/` folder** (`faiss_index.bin`, `faiss_index_metadata.json`, `knowledge_embeddings.json` are gitignored or absent locally). This project rebuilds them regardless.
- **Retrieval today:** meaning-only search, FAISS `IndexFlatIP`, top-5 (`backend/retrieval/config.py:DEFAULT_K`).
- **Generation today:** one Groq call to `llama-3.3-70b-versatile`, temperature 0, strict prompt (`backend/generation/prompt_builder.py`).
- **Hardware:** local RTX 4050 Laptop GPU (6 GB). The embedding provider already auto-selects CUDA (`sentence_transformer_provider.py:31`), **but `requirements.txt` pins CPU-only PyTorch**, so the GPU is not used.
- **Groq free tier:** the 70B model has a tight **daily token cap**. Check the exact number in the Groq console. At 5–7K tokens per question, that allows only a few dozen questions a day. The 8B model's limits are much higher.
- **Existing seams to reuse:** `EmbeddingProvider` and `LLMProvider` abstractions; the `RAGEngine` orchestrator; the `/ask` endpoint with `top_k`.

## 6. Approaches considered

| | Approach | Fixes | Cost |
|---|---|---|---|
| **A** | **Better search:** hybrid keyword (BM25) + meaning search, a cross-encoder re-ranker, context headers on chunks, a looser refusal rule | Mostly 1, 3, 4 | About a week; per-question cost unchanged or lower |
| **B** | **A + question planning:** broad questions are split into smaller ones, each is searched, and the results are merged | 2 (broad questions) | Extra LLM calls per broad question, so more rate-limit pressure |
| C | **Pre-built knowledge layer:** summaries and character profiles generated ahead of time and searched alongside the text | 2, best of all | LLM pass over 4.6M words (days on the free tier); its own project |

**Chosen: A, then B, with a test set built first. C is deferred.**
A fixes most failure types for little cost and is a prerequisite for B. B fixes broad questions while keeping cost down through the rate-limit measures in §6.5. C is the strongest fix for broad questions but too expensive to start with. Revisit it if B's broad-question scores stay low.

### 6.0 Step −1: Complete the book (in parallel, owner-led)

- **The owner sources a complete copy** of the novel (EPUB), one they are entitled to use.
- **The work does not wait for it.** Steps 0–3 proceed on the current 2,237 chapters. After the GPU change, re-running extract → clean → chunk → embed → index takes minutes, so swapping in the full book later is cheap.
- **Pipeline requirement:** the extraction and cleaning scripts must handle the new file's chapter numbering and any side stories or extras without hand edits. Verify that the chapter numbers run in order with no gaps after re-extraction. Side stories get chapter numbers after the main story, so the spoiler filter still works.
- **Test set:** until the full book is in, questions about chapters after 2,237 are tagged `pending_full_book` and left out of scoring. This way "not in the book" questions stay honest.

### 6.1 Step 0: Test set and scoring (done first)

- A file of about 30 questions (`data/eval/questions.json`, or similar), covering all four failure types plus easy controls:
  - exact-name lookups ("What does Spring Autumn Cicada do?")
  - character facts ("Who is Bai Ning Bing?")
  - events ("What happened at the Bao clan battle…")
  - broad, book-spanning questions ("How did Fang Yuan's rank change…")
  - questions whose answer is genuinely *not* in the book (to check that refusal still works)
- Each entry has the question, the **reference answer**, the **chapter(s)** where the answer is found, and a category tag.
- **Claude drafts the questions; the project owner writes the reference answers and chapters**, because they know the book.
- A script (`scripts/eval_answers.py`) runs the set through the pipeline and reports, per category:
  - **Search hit rate:** did a passage from an expected chapter appear in the passages sent to the LLM?
  - **Refusal correctness:** refused when it should, answered when it should.
  - **Answer correctness:** judged against the reference answer by an LLM grader on the 8B model, which keeps cost low. Results are spot-checked by hand.
- **Broad questions are scored on coverage**, not just on a single hit: the share of the expected chapters/arcs that appear among the retrieved passages. Reference data for broad questions therefore lists several chapters, grouped by arc. *(Builder's call.)*
- **Search-only mode.** Search hit rate and coverage need no LLM, so they can run as often as needed for free. Full runs (with answers) are the expensive part.
- **Budget for full runs (owner's decision):** use Groq's **paid** developer tier, with a total budget of about **$2–3** for this project's evaluation. The harness takes the API key from its own env var (`GROQ_EVAL_API_KEY`, falling back to `GROQ_API_KEY`). It also prints the token usage and estimated cost of each run, plus a running total, so spending stays visible against the budget. Expect a full run to cost well under $0.50. The search-only mode remains free and is used for all tuning inside a step.
- **Gating is per step** (baseline → A → B), not per sub-change. Sub-changes inside A are tuned with free search-only runs. A step "wins" if answer correctness rises by at least 2 questions overall, and no category loses more than 1 question. Borderline results are re-run once. *(Builder's call.)*
- Results are saved per run (a timestamped JSON) so runs can be compared. **Baseline the current system before changing anything.**

### 6.2 Step 1: GPU re-embedding

- Install the CUDA build of PyTorch for local work. Keep the **CPU build in `Dockerfile.backend`** so the server image stays small and portable. Split requirements (e.g. `requirements-gpu.txt`) or document the install command.
- Use fp16 on GPU when re-embedding. Target: the full re-embed plus index rebuild runs in about 10 minutes.

### 6.3 Step 2: Approach A, better search

**a. Re-chunk to fit the embedding model.** `bge-large-en-v1.5` reads at most 512 tokens (`MAX_SEQUENCE_LENGTH=512`), but the median chunk is about 525 words (about 700 tokens). About 7,300 of the 9,259 chunks are over about 380 words, so **most chunks' endings are never embedded today**. That is a likely major cause of failure type 1. Re-chunk with the existing scene-aware rules to a target of about **300–350 words**, so the chunk *plus its context header* (b) fits inside 512 tokens. Merge chunks under about 100 words into a neighbour *in the same chapter*, never across chapters (that would break chapter filtering). Chunk IDs will change. This is acceptable because nothing outside the pipeline stores them (the answer cache is versioned, see g). Update the chunk integrity tests. *(Builder's call.)*

**b. Context headers.** Before embedding, prefix each chunk with a short header, e.g. `Chapter 412: <title>. Characters: Fang Yuan, Bai Ning Bing.` The header is used for embedding and keyword search, while the **displayed content stays the original text**. Character names come from a name list matched against the text: a seed list maintained by hand plus capitalised-name frequency. No LLM pass is needed.

**c. Hybrid search.** Add a BM25 keyword index (e.g. `rank_bm25` or similar, built at index time and saved next to FAISS). For each question, take about 30 candidates from each search and combine them with reciprocal rank fusion.

**d. Re-ranker.** Score the merged candidates with a cross-encoder and keep the best **6–8**. This both improves quality and cuts tokens. No server exists yet, so size it for a modest CPU host (assume 2–4 vCPU, 8 GB RAM) and a target of **under 3 s for search + re-rank** on CPU. Start with `BAAI/bge-reranker-base` and about 30 candidates. Drop to a smaller model or fewer candidates if that target is missed. Revisit when the deployment host is chosen. *(Builder's call.)*

**e. Chapter filter hook.** `Retriever.retrieve(query, top_k, max_chapter=None)` filters candidates by `chapter_number` when set. It is tested, but **not** exposed through `/ask` or the UI in this project.

**API contract.** `/ask` stays backward-compatible. `top_k` is still accepted, but it now caps the number of passages sent to the LLM *after* re-ranking (the default becomes 8). The frontend's `top_k: 5` keeps working. The cache key includes the effective passage count. *(Builder's call.)*

**f. Prompt changes.**
- Replace "if in doubt, refuse" with: answer what the passages support; if they cover only part of the question, say which part is missing; use the exact fallback sentence only when *nothing* relevant was found.
- Keep the rule to answer only from the context, and keep the `[chunk_id]` citations.
- Tell the model to name characters explicitly instead of using pronouns when passages disagree.

**g. Answer cache.** Cache answers keyed by the normalised question text plus `max_chapter`, plus a version string for the index/prompt (so a rebuild invalidates old answers). A simple on-disk store is fine at this stage (e.g. SQLite).

**Exit check for A:** the test set improves over the baseline on search hit rate and answer correctness, and refusal correctness on "not in book" questions does not drop.

### 6.4 Step 3: Approach B, question planning

- **Router:** a cheap check (an 8B call, or simple rules) decides whether the question is *simple* or *broad*. Simple questions go straight down path A.
- **Planner (8B model):** splits a broad question into 2–4 smaller searches (e.g. by arc or period).
- Each smaller search runs the A pipeline. The results are de-duplicated and re-ranked together, and the best ~8–10 go to the **70B model** for one final answer.
- At most **1 call to the 70B model per question**, always. Planning only adds 8B calls.

**Exit check for B:** broad-question scores improve over A, and other categories do not get worse.

### 6.5 Rate-limit handling

Built as part of A and B:
1. Use the small model (Llama 3.1 8B) for routing, planning and evaluation grading; use the 70B model only for the final answer.
2. Plan only for broad questions.
3. Cache answers (§6.3g).
4. Send fewer, better passages (re-ranker, §6.3d).

5. **On a Groq 429 for the final answer:** retry once after a short backoff. If it fails again, answer with the 8B model and mark the response as degraded (a `degraded: true` field in the response). If that also fails, return a clear "busy, try again shortly" message with HTTP 503, never a raw 500. This is small and makes the §2 goal true now. *(Builder's call.)*

At deploy time (designed now, built in the deployment project):

6. **Backup provider:** a second `LLMProvider` (another host serving Llama) that is used before falling back to the 8B model, or Groq's paid tier once traffic justifies it.
7. **Per-user/IP rate limit** on `/ask`.

## 7. What the project owner decided

- The target audience is both finished and mid-read readers; neither can be dropped.
- Answer quality comes before new features.
- The order is test set first, then A, then B. C is deferred.
- Use the local GPU for re-embedding.
- The current book copy is incomplete (it ends at chapter 2,237); a complete copy is needed.
- Groq rate limits must be handled as part of this work, not left until later.

## 8. Left to the builder (Claude's calls; correct any)

- Exact libraries (BM25 implementation, re-ranker size), fusion parameters, and candidate counts, all tuned against the test set.
- The tiny-chunk merge threshold (start at 100 words).
- The source for the character name list and how it is matched.
- The cache store and the format of the cache key.
- The evaluation grader prompt and how answer correctness is scored.
- File layout for the new modules, following `docs/CODING_STANDARDS.md` and the existing provider pattern.

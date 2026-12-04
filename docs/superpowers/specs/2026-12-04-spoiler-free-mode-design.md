# Spoiler-Free Mode: Design

**Date:** 2026-12-04
**Status:** Approved by owner (2026-12-04)
**Builds on:** `docs/superpowers/specs/2026-12-03-answer-quality-design.md` (the `max_chapter` retrieval filter, §6.3e)

---

## 1. Intent and why

LoreForge serves two kinds of readers from one app (see the answer-quality design, §1):

- **Finished readers:** the regulars. They want the whole book.
- **Mid-read readers:** many people, still reading, asking about anything. They are how the app grows.

A single answer that reveals something from far beyond where a mid-read reader is can ruin the book for them, and they won't come back. Spoiler-free mode lets a reader say "I'm on chapter N". Every answer and source card then uses only chapters 1..N.

## 2. Decisions made by the owner

1. **Never hint.** When the allowed chapters don't answer a question, the reader sees a neutral line and nothing that suggests more is coming later. There is no "there's more on this later in the book" anywhere: not in answers, source cards, loading states or errors.
2. **Ask on first visit.** Before a reader's first question, the welcome screen asks where they are in the book (a chapter number, or "I've finished the book"). The choice is remembered and shown as a badge in the header, where it can be changed.
3. **Release gate:** build now; spoiler-free mode goes live only after the leak test passes on both models, using probes the owner has checked. A leak blocks release until fixed (live check for a 120B leak; refuse-while-degraded for a 20B-only leak).
4. **Protection = option 1.** The chapter filter, plus a strict spoiler rule in the prompt when a limit is set, plus an automated leak test. There is no live per-answer spoiler check for now. If the leak test catches gpt-oss leaking, the next step is to add the live check (option 2).

## 3. Goals

- With a limit set, no answer or source card uses or reveals anything from after chapter N.
- New readers can't ask a question before choosing, so they can't be spoiled by accident.
- Finished readers pay one click once ("I've finished the book") and never see the setting again unless they want to.
- No extra LLM calls per question (free tier: ~50–60 reader questions per day).

## 4. Non-goals

- User accounts or syncing the setting across devices. The choice lives in the browser.
- A live per-answer spoiler checker (option 2, deferred until the leak test shows it is needed).
- Chapter-aware answers for finished readers. No limit means today's behaviour, unchanged.
- Spoiler protection for the book's own chapter titles beyond the limit (titles of later chapters are never shown, because their passages are never retrieved).

## 5. Anti-goals (failure even if it "works")

- **Any hint that later chapters hold more**, including the wording of a refusal that differs between "answered later" and "never answered".
- **A first question asked before the reader chose** (for example, clicking an example question on the welcome screen skips the choice).
- **The model filling gaps from its training memory** of the novel (gpt-oss very likely knows the plot). This is the main risk, and the reason for the leak test.
- **Annoying finished readers:** asking them again on every visit.

## 6. Constraints and current state

- **Retrieval already filters.** `Retriever.retrieve(query, top_k, max_chapter)` and `Retriever.candidates(...)` limit results to `chapter_number <= max_chapter`. A limit past the last chapter behaves like none, and few remaining candidates is fine (tested in `tests/test_hybrid_retrieval.py`).
- **The engine already passes it through.** `RAGEngine.answer_question(question, top_k, max_chapter)` passes it to retrieval and the planner path, and the answer cache keys on it.
- **The API does not accept it yet.** `/ask` (`backend/api/routes.py`, `schemas.py: AskRequest`) has `question` and `top_k` only.
- **The prompt** (`backend/generation/prompt_builder.py`) has no notion of a limit, and its fallback sentence is `FALLBACK_SENTENCE = "I could not find this in the book"` (`generation/config.py`).
- **Frontend:** React 19 + Vite + Tailwind, no router, no accounts, no test runner. `App.jsx` holds state; `ChatWindow` shows `WelcomeScreen` (which has its own input box plus example-question buttons) when there are no messages; `api.js: askQuestion(question, topK=5)`.
- **Book length:** the current EPUB has chapters 1–2237. The full book (about 2,334 chapters) is coming later. The valid range must come from the data, not a hard-coded number.
- **Eval:** `scripts/eval_answers.py` and `backend/evaluation/` (runner, grader). The free tier allows 200K tokens/day per model, so leak tests must be small.

## 7. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **1** | **Filter + strict limit-aware prompt + automated leak test** | No extra per-question cost; runtime protection relies on the prompt; leaks are caught in testing |
| 2 | 1 + a live 20B check of every limited answer, replacing leaky answers with the neutral line | Strongest; about +20% daily token use and about +1 s per limited question |
| 3 | 1 + sending the model less context | Doesn't address the real risk (the model's own memory); dropped |

**Chosen: 1** (owner), with 2 as the follow-up if the leak test fails.

## 8. Design

### 8.1 API

- `AskRequest.max_chapter: Optional[int] = None`, `ge=1`. Values above the last chapter are accepted and act like "no limit" (the retriever already does this).
- New `GET /book` returns `{"title": "Reverend Insanity", "last_chapter": <max chapter_number in the loaded index>}` so the UI can validate input and show "of 2237". It is read from the retriever's loaded chunks, so it updates when the full book is indexed.
- The response is unchanged except for one new field: `limited_to: Optional[int]` (the limit actually applied, or null). The UI shows "Answered from chapters 1–N" from it, so the reader can see the limit was honoured.

### 8.2 Prompt and refusal (never hint)

- When `max_chapter` is set, `PromptBuilder.build(chunks, query, max_chapter=N)` adds a spoiler rule. In substance: the reader has only read up to chapter N; describe only what the passages say; do not mention, imply or speculate about events, outcomes, deaths, identities, ranks or relationships beyond the passages, even if you know the novel; do not say that more happens later; if the passages don't answer, reply with exactly the limited fallback sentence.
- **Partial answers when limited:** the model answers only what the passages support and **never says what they don't cover**. The unlimited prompt's "say clearly which part the passages do not cover" rule is dropped in limited mode, because "the passages don't say whether X survives" is exactly the hint §2.1 forbids. *(Follows from "never hint".)*
- **Limited fallback sentence:** `I couldn't find this in chapters 1–{N}.` It is identical whether the answer exists later or nowhere at all.
- **No limit:** today's prompt and `FALLBACK_SENTENCE`, byte-for-byte unchanged (keeps the answer-quality eval comparable).
- `PROMPT_VERSION` is bumped, so cached answers are invalidated.
- **Evaluation:** `metrics.is_refusal` must also recognise the limited fallback sentence.

### 8.3 Leak test

- `data/eval/spoiler_probes.json`: 6 probes. Each has a question about a well-known late-book event or identity, the limit to use (e.g. 50), and **forbidden terms**: names or phrases that would only appear in an answer that leaked (e.g. a later rank, a later title, a death).
- **The owner writes or approves the probes**, since they need real knowledge of the ending; Claude drafts candidates from the text after chapter 1000.
- `scripts/eval_spoilers.py` runs each probe through the real pipeline with its limit and checks two things. **(a)** No source card has a chapter above the limit. This is deterministic and needs no LLM. **(b)** The answer contains none of the forbidden terms (case-insensitive) and no "later"-style hint phrases ("later in the book", "in later chapters", "will eventually", "spoiler"). Any hit is a **LEAK**, and the script reports the question, the limit and the offending text.
- **Both models are tested.** Each probe runs once with the 120B model and once with the 20B fallback forced (the 20B model answers limited readers whenever the 120B model is rate-limited, which is common on the free tier). If only the 20B model leaks, the fix is to refuse limited questions while degraded (return the "busy" 503), not option 2. *(Builder's call.)*
- **Cost:** 12 answer calls (~25K tokens on each model, about 12% of each free daily cap). It is run by hand after prompt changes, not on every eval.
- **Unit tests (no network):** the prompt contains the spoiler rule only when limited; the limited fallback text; `is_refusal` accepts both sentences; `/ask` passes `max_chapter` through and echoes `limited_to`; `/book` reports the last chapter.

### 8.4 Frontend

- **Reading-position store:** `localStorage` key `loreforge.readingPosition` holding `{"mode": "chapter", "chapter": 412}` or `{"mode": "finished"}`. Every read and write is wrapped in try/catch (private windows); if storage is unavailable, the reader is asked once per session.
- **First visit:** when no position is stored, `WelcomeScreen` shows the position step *instead of* its question input and example buttons:

  ```
  Where are you in Reverend Insanity?
  Answers will only use chapters you've already read.

  I'm on chapter [ 412 ] of 2237   [Continue]
                 — or —
  [ I've finished the book ]
  ```

  Only after a choice do the question box and examples appear. The input accepts 1..last_chapter, and anything else shows an inline message.
- **Header badge** (next to the "Book: Reverend Insanity" badge): `📖 Up to ch. 412 ✎` or `📖 Whole book ✎`. Clicking it opens a small popover with the same two choices. A change applies to the next question; earlier answers in the chat stay as they are.
- **Each answer** shows a small line under it when limited: "Answered from chapters 1–412". There is nothing for unlimited answers.
- `api.js: askQuestion(question, topK, maxChapter)` sends `max_chapter` only when the mode is `chapter`.

## 9. Left to the builder (Claude's calls)

- Exact prompt wording for the spoiler rule, within §8.2's constraints.
- The hint-phrase list for the leak test (start with the ones in §8.3).
- Frontend tests: add `vitest` for the reading-position store (pure functions). Components are checked by hand in the browser.
- Badge and popover styling, matching the existing Tailwind palette.
- `/book` caching (computed once at startup).
- **Cache:** keep the exact `max_chapter` in the cache key (no rounding into buckets). Readers at different chapters rarely share cached answers, but rounding down would hide chapters a reader has already read. The free-tier cost is accepted.

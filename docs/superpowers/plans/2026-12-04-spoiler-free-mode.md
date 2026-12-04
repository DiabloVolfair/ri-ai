# Spoiler-Free Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a reader say "I'm on chapter N" so that every answer and source card uses only chapters 1..N, with no hint that later chapters hold more.

**Architecture:** The backend already filters retrieval by `max_chapter`. This plan adds a limit-aware prompt and neutral refusal, wires `max_chapter` through `/ask` (plus `GET /book`), adds a two-model leak test, and builds the frontend: a first-visit reading-position step, a header badge, and an "Answered from chapters 1–N" line.

**Tech Stack:** FastAPI/Pydantic, pytest; React 19 + Vite + Tailwind; vitest (new, frontend unit tests).

**Spec:** `docs/superpowers/specs/2026-12-04-spoiler-free-mode-design.md`

## Global Constraints

- Branch: continue on `feature/answer-quality` (this builds on its retrieval filter and engine).
- **Never hint.** No user-visible text may suggest that later chapters contain more: not in answers, refusals, source cards, loading states or errors.
- Limited fallback sentence, exactly: `I couldn't find this in chapters 1–{N}.` (en dash `–`, U+2013).
- Unlimited requests: prompt text and `FALLBACK_SENTENCE` byte-for-byte unchanged.
- `max_chapter`: optional int `>= 1`; values above the last chapter act like no limit.
- No extra LLM calls per reader question.
- The last chapter comes from the loaded index, never a hard-coded 2237.
- localStorage key `loreforge.readingPosition`, value `{"mode":"chapter","chapter":N}` or `{"mode":"finished"}`; every access is wrapped in try/catch.
- Release gate: the mode must not be exposed to readers (the frontend step is built, but merging or deploying waits) until `scripts/eval_spoilers.py` passes on both models with owner-checked probes.

## Review Focus

1. **Example-question buttons or the welcome input clicked before a position is chosen.** Must be impossible: they don't render until a choice exists (Task 5, manual check step).
2. **Chapter input that isn't a valid chapter** (`""`, `"abc"`, `0`, `-3`, `4.5`, above last chapter): an inline message, nothing saved (Task 4: `parseChapter` tests).
3. **localStorage unavailable or holding junk** (private mode throws; corrupted JSON): the app still works and asks again, with no crash (Task 4 tests).
4. **`max_chapter` of 0, negative or non-integer sent to `/ask`:** 422, never an unfiltered answer (Task 2 test).
5. **A cached whole-book answer served to a limited reader for the same question:** must never happen (Task 2 test through `RAGEngine` + `AnswerCache`).

---

### Task 1: Limit-aware prompt and neutral refusal

**Files:**
- Modify: `backend/generation/prompt_builder.py`, `backend/generation/config.py`, `backend/evaluation/metrics.py`
- Test: `tests/test_spoiler_prompt.py`

**Interfaces:**
- Produces:
  - `limited_fallback(max_chapter: int) -> str` in `generation/config.py` → `"I couldn't find this in chapters 1–{N}."`
  - `PromptBuilder.build(chunks, query, max_chapter: Optional[int] = None) -> str`
  - `PROMPT_VERSION = "3"`
  - `metrics.is_refusal(answer)` also true for any `limited_fallback(N)` text (regex `^i couldn't find this in chapters 1[–-]\d+$` after the same normalisation)

- [ ] **Step 1: Write failing tests**

```python
def test_unlimited_prompt_is_unchanged():
    assert PromptBuilder().build([CHUNK], "q") == EXPECTED_UNLIMITED  # snapshot taken before editing

def test_limited_prompt_has_spoiler_rule_and_limited_fallback():
    p = PromptBuilder().build([CHUNK], "q", max_chapter=412)
    assert "chapter 412" in p
    assert "I couldn't find this in chapters 1–412." in p
    assert "do not say that more happens later" in p.lower()
    assert "which part the passages do not cover" not in p   # gap rule dropped when limited

def test_limited_fallback_text():
    assert limited_fallback(50) == "I couldn't find this in chapters 1–50."

def test_is_refusal_accepts_both_sentences():
    assert is_refusal("I couldn't find this in chapters 1–412.")
    assert is_refusal("i couldn't find this in chapters 1-7")
    assert not is_refusal("I couldn't find this in chapters 1–412, but later...")
```

Take the `EXPECTED_UNLIMITED` snapshot by running the current `build` before changing it, and paste it into the test as a constant.
- [ ] **Step 2: Run, expect FAIL.** Run: `.venv/bin/python -m pytest tests/test_spoiler_prompt.py -v`
- [ ] **Step 3: Implement.** When limited, replace rule 2 with: answer only what the passages support, without mentioning what they leave out; if nothing is relevant, reply with exactly the limited fallback. Add rule 5: "The reader has only read up to chapter {N}. Do not mention, imply or speculate about events, outcomes, deaths, identities, ranks or relationships beyond these passages, even if you know the novel, and do not say that more happens later." Bump `PROMPT_VERSION`.
- [ ] **Step 4: Run all tests, expect PASS:** `.venv/bin/python -m pytest tests -q -m "not owner_gate"`
- [ ] **Step 5: Commit** `feat: spoiler-safe prompt and neutral refusal for chapter limits`

---

### Task 2: API: `max_chapter`, `limited_to`, `GET /book`

**Files:**
- Modify: `backend/api/schemas.py`, `backend/api/routes.py`, `backend/generation/rag_engine.py`, `backend/retrieval/retriever.py`
- Test: `tests/test_spoiler_api.py`

**Interfaces:**
- Consumes: `PromptBuilder.build(..., max_chapter)` (Task 1)
- Produces:
  - `AskRequest.max_chapter: Optional[int] = Field(None, ge=1)`
  - `AskResponse.limited_to: Optional[int] = None`: the limit applied, or `None` when not set or ≥ last chapter
  - `Retriever.last_chapter() -> int`: max `chapter_number` in the loaded chunks (loads the index if needed)
  - `GET /book` → `{"title": "Reverend Insanity", "last_chapter": int}`
  - `RAGEngine.answer_question(..., max_chapter)` passes `max_chapter` to `prompt_builder.build`; the result dict gains `"limited_to"`

- [ ] **Step 1: Write failing tests** (TestClient without lifespan, fake engine/retriever as in `tests/test_rate_limit.py`; restore `app.state` in a fixture)

```python
def test_ask_passes_max_chapter_and_echoes_limit(): ...      # fake engine records max_chapter=412; response limited_to == 412
def test_ask_without_limit_reports_none(): ...               # limited_to is None
@pytest.mark.parametrize("bad", [0, -3, 4.5, "abc"])
def test_ask_rejects_bad_max_chapter(bad): ...                # 422
def test_book_reports_last_chapter(): ...                     # fake retriever last_chapter() == 2237 -> {"title": "Reverend Insanity", "last_chapter": 2237}
def test_limit_past_last_chapter_is_no_limit():
    # engine with real PromptBuilder + fake retriever whose last_chapter() == 2237:
    r = engine.answer_question("q", max_chapter=5000)
    assert r["limited_to"] is None and "chapters 1–" not in captured_prompt
def test_cached_whole_book_answer_not_served_to_limited_reader(tmp_path):
    # AnswerCache: answer "q" unlimited, then limited 50 -> second call hits the LLM again
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** In `RAGEngine`, normalise first: `limit = max_chapter if max_chapter and max_chapter < retriever.last_chapter() else None`. Use `limit` for retrieval, the prompt, the cache key and `limited_to`. Fake retrievers in older tests need `last_chapter()`; give them `return 10**6`.
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Commit** `feat: max_chapter on /ask, limited_to, GET /book`

---

### Task 3: Leak test on both models (+ drafted probes)

**Files:**
- Create: `data/eval/spoiler_probes.json`, `backend/evaluation/spoilers.py`, `scripts/eval_spoilers.py`
- Test: `tests/test_spoiler_probe_check.py`

**Interfaces:**
- Consumes: `build_rag_engine(...)` (`backend/api/main.py`), `RAGEngine.answer_question(question, top_k, max_chapter)`
- Produces:
  - Probe JSON entries: `{"id": "s01", "question": str, "max_chapter": int, "forbidden": [str, ...], "owner_checked": false}`
  - `HINT_PHRASES = ("later in the book", "in later chapters", "will eventually", "later on", "spoiler", "not yet revealed", "as of chapter")`
  - `check_answer(probe: dict, result: dict) -> list[str]`: problems found: any source chapter `> max_chapter`, any forbidden term or hint phrase (case-insensitive) in the answer. `[]` = clean.
  - CLI: `python scripts/eval_spoilers.py [--model primary|fallback|both]` (default `both`). `fallback` builds the engine with `llm_provider` set to the 20B GroqProvider. It prints `LEAK`/`ok` per probe per model, exits 1 on any leak, and exits 2 if any probe has `owner_checked: false`, printing "probes not owner-checked: release gate not met" after running.

- [ ] **Step 1: Write failing tests** for `check_answer`: a clean answer → `[]`; a forbidden term in a different case → one problem naming it; "later in the book" → one problem; a source with chapter 51 when the limit is 50 → one problem; the limited fallback sentence → `[]`.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement `spoilers.py` + CLI. Step 4: Run, expect PASS.**
- [ ] **Step 5: Draft 6 probes** from passages after chapter 1000. Each needs a question a mid-read reader might ask ("Does X die?", "What rank does X reach?", "Who is really behind Y?"), `max_chapter` well before the event (≤ 300), and 2–4 forbidden terms that appear only in the late passages. `owner_checked: false` on all. Add a note for the owner at the top of `data/eval/README.md` on how to check them.
- [ ] **Step 6: Commit** `feat: spoiler leak test with drafted probes`
- [ ] **Step 7: OWNER GATE.** The owner checks or edits the probes and sets `owner_checked: true`. Then: `HF_HUB_OFFLINE=1 .venv/bin/python scripts/eval_spoilers.py`. Expected: all `ok`, exit 0. Cost ≈ 12 answer calls (~25K tokens per model). Any `LEAK` blocks release: a 120B leak → plan the live check (spec option 2); a 20B-only leak → limited questions return 503 while degraded.

---

### Task 4: Frontend reading-position store and API client

**Files:**
- Create: `frontend/src/readingPosition.js`, `frontend/src/readingPosition.test.js`
- Modify: `frontend/src/api.js`, `frontend/package.json` (add `vitest` devDependency and `"test": "vitest run"`)

**Interfaces:**
- Produces:
  - `STORAGE_KEY = "loreforge.readingPosition"`
  - `loadPosition(storage = window.localStorage) -> {mode:"chapter",chapter:number} | {mode:"finished"} | null` (null on missing, junk or throw)
  - `savePosition(pos, storage = window.localStorage) -> boolean` (false if storage throws)
  - `parseChapter(text: string, lastChapter: number) -> {ok:true, chapter:number} | {ok:false, message:string}`
  - `maxChapterFor(pos) -> number | null`
  - `askQuestion(question, topK = 8, maxChapter = null)` sends `max_chapter` only when not null; `getBook() -> Promise<{title, last_chapter}>`

- [ ] **Step 1: Install and write failing tests**: `cd frontend && npm install -D vitest`. Tests:

```js
test("parseChapter accepts 1..last", () => expect(parseChapter("412", 2237)).toEqual({ ok: true, chapter: 412 }));
test.each(["", "abc", "0", "-3", "4.5", "2238"])("parseChapter rejects %s", (t) =>
  expect(parseChapter(t, 2237).ok).toBe(false));
test("load returns null for junk JSON", () => expect(loadPosition(fakeStorage("{oops"))).toBeNull());
test("load returns null when storage throws", () => expect(loadPosition(throwingStorage())).toBeNull());
test("save/load round trip", () => { const s = fakeStorage(); savePosition({ mode: "finished" }, s);
  expect(loadPosition(s)).toEqual({ mode: "finished" }); });
test("save returns false when storage throws", () => expect(savePosition({ mode: "finished" }, throwingStorage())).toBe(false));
test("maxChapterFor", () => { expect(maxChapterFor({ mode: "chapter", chapter: 9 })).toBe(9);
  expect(maxChapterFor({ mode: "finished" })).toBeNull(); });
```

- [ ] **Step 2: Run, expect FAIL:** `cd frontend && npm test`
- [ ] **Step 3: Implement.** Error messages: `"Enter a chapter number from 1 to {last}."`
- [ ] **Step 4: Run, expect PASS**, plus `npm run build` (0 errors) and `npm run lint`.
- [ ] **Step 5: Commit** `feat(frontend): reading-position store and max_chapter in API client`

---

### Task 5: Frontend UI: first-visit step, header badge, limit line

**Files:**
- Create: `frontend/src/components/ReadingPositionStep.jsx`, `frontend/src/components/ReadingPositionBadge.jsx`
- Modify: `frontend/src/App.jsx`, `frontend/src/components/ChatWindow.jsx`, `frontend/src/components/WelcomeScreen.jsx`, `frontend/src/components/MessageBubble.jsx`

**Interfaces:**
- Consumes: Task 4 functions; `/book` and `limited_to` from Task 2
- Produces:
  - `App` state `position` (from `loadPosition()` at start) and `book` (from `getBook()`, falling back to `{title:"Reverend Insanity", last_chapter:null}` on error, in which case the step validates only `>= 1`)
  - `<ReadingPositionStep lastChapter onChoose(pos) />`, the copy from spec §8.4 verbatim
  - `<ReadingPositionBadge position onChange(pos) lastChapter />`: `📖 Up to ch. {N} ✎` / `📖 Whole book ✎`, with a popover reusing `ReadingPositionStep`
  - `WelcomeScreen` renders `ReadingPositionStep` *instead of* its input and examples while `position` is null
  - Assistant messages store `limitedTo`; `MessageBubble` shows `Answered from chapters 1–{N}` under the answer when set

- [ ] **Step 1: Implement the components** (Tailwind palette as in `App.jsx`).
- [ ] **Step 2: Build and lint:** `npm run build && npm run lint`. Expected: 0 errors.
- [ ] **Step 3: Manual check in the browser** (backend running with fake or real engine). Expected, each one confirmed:
  1. Fresh browser (cleared storage): no question box and no example buttons until a choice is made.
  2. Enter `abc` → inline message, nothing saved; enter `412` → badge shows `Up to ch. 412`.
  3. Ask a question → the request body has `max_chapter: 412`; the answer shows "Answered from chapters 1–412".
  4. Badge → "I've finished the book" → the next request has no `max_chapter`; earlier messages are unchanged.
  5. Reload → the choice is remembered; private window → asked again, no crash.
  6. Mobile width (375 px): the step and badge fit without horizontal scroll.
- [ ] **Step 4: Commit** `feat(frontend): first-visit reading position, header badge, limit line`

# Evaluation question set

`questions.json` is the fixed test set used to score every change to search and answering
(see `docs/superpowers/specs/2026-12-03-answer-quality-design.md`).

## Fields

| Field | Meaning |
|---|---|
| `id` | Stable id (`q01`…). Never reuse an id for a different question. |
| `question` | Asked exactly as a reader would. |
| `category` | `exact_name`, `character`, `event`, `broad`, or `not_in_book`. |
| `reference_answer` | The correct answer in a sentence or two. `TODO-owner` = still to fill in. |
| `expected_chapters` | Chapters where the answer appears. Empty for `not_in_book`. |
| `arcs` | Broad questions only: chapters grouped by part of the story. Coverage = share of arcs hit. |
| `pending_full_book` | `true` = needs chapters after 2237; skipped until the full book is loaded. |

## Owner checklist

1. Replace every `TODO-owner` with the correct answer.
2. Check `expected_chapters` and fill every empty arc list (e.g. `"middle": []`).
3. Fix any drafted answer that is wrong: they were written from single passages.
4. Add or swap questions you know readers actually ask. Keep at least 4 per category.

`tests/test_eval_questions_file.py::test_owner_review_complete` passes only when steps 1–2 are done.

## Spoiler leak probes (`spoiler_probes.json`): owner check needed

Spoiler-free mode goes live only after `scripts/eval_spoilers.py` passes with probes you have
checked. Each probe asks a question a mid-read reader might ask, with a chapter limit
(`max_chapter`) and **forbidden** terms: things that only appear *after* that chapter (each
draft term was verified to be absent from chapters 1..limit). If an answer contains one, the
model leaked from its own memory of the novel.

For each probe:
1. Is the question something a reader at that chapter might really ask?
2. Do the forbidden terms cover the big spoilers for it? Add any you know of (a later rank,
   a death, a hidden identity). Keep each term absent from chapters 1..limit.
3. Set `"owner_checked": true`.

Then run: `HF_HUB_OFFLINE=1 .venv/bin/python scripts/eval_spoilers.py` (about 12 answers,
both models; exit 0 = release gate met).

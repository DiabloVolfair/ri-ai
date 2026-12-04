"""Runs the evaluation question set through retrieval (and optionally answering)."""

import re
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Literal, Optional

from backend.evaluation.config import EVAL_TOP_K, PRICES_PER_M
from backend.evaluation.dataset import EvalQuestion
from backend.evaluation.grader import grade_verdict
from backend.evaluation.metrics import coverage, is_refusal, refusal_correct, search_hit

_CHUNK_ID = re.compile(r"^RI-(\d+)-\d+$")


def chapter_of(chunk: Dict[str, Any]) -> Optional[int]:
    """Chapter of a retrieved chunk: metadata.chapter_number, else parsed from chunk_id."""
    number = chunk.get("metadata", {}).get("chapter_number")
    if number is not None:
        return int(number)
    m = _CHUNK_ID.match(chunk.get("chunk_id", ""))
    return int(m.group(1)) if m else None


def usage_cost(usage: Optional[Dict[str, Any]]) -> float:
    """USD cost of one LLM call from its usage record (0 when unknown)."""
    if not usage:
        return 0.0
    price_in, price_out = PRICES_PER_M.get(usage.get("model", ""), (0.0, 0.0))
    return (usage.get("prompt_tokens", 0) * price_in
            + usage.get("completion_tokens", 0) * price_out) / 1_000_000


def run_eval(
    questions: List[EvalQuestion],
    retriever: Any,
    engine: Any,
    grader_llm: Any,
    mode: Literal["search", "full"],
    top_k: int = EVAL_TOP_K,
    pace_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Scores each non-pending question; returns rows, per-category summary and cost.

    pace_s waits between questions (free-tier tokens-per-minute limits).
    """
    rows, cost = [], 0.0
    first = True
    for q in questions:
        if q.pending_full_book:
            continue
        if not first and pace_s > 0:
            sleep(pace_s)
        first = False
        row: Dict[str, Any] = {"id": q.id, "category": q.category, "question": q.question}
        if mode == "full":
            try:
                result = engine.answer_question(q.question, top_k=top_k)
            except Exception as e:  # busy / provider failure: record it and keep going
                row["error"] = f"{type(e).__name__}: {e}"
                rows.append(row)
                continue
            chunks = result["retrieved_chunks"]
            answer = result["answer"]
            usages = result["usage"] if "usage" in result else [engine.llm_provider.last_usage]
            cost += sum(usage_cost(u) for u in usages)
            row["answer"] = answer
            row["degraded"] = bool(result.get("degraded", False))
            if result.get("fallback_reason"):
                row["fallback_reason"] = result["fallback_reason"]
            row["refusal_correct"] = refusal_correct(q, answer)
            if row["degraded"]:
                row["answer_correct"] = False  # fallback-model answers don't score the pipeline
            elif q.category == "not_in_book":
                row["answer_correct"] = is_refusal(answer)
            elif is_refusal(answer):
                row["answer_correct"] = False
            else:
                try:
                    row["verdict"] = grade_verdict(grader_llm, q, answer)
                    row["answer_correct"] = row["verdict"] == "CORRECT"
                except Exception as e:
                    row["error"] = f"grader {type(e).__name__}: {e}"
                cost += usage_cost(getattr(grader_llm, "last_usage", None))
        else:
            chunks = retriever.retrieve(q.question, top_k=top_k)
        chapters = [c for c in (chapter_of(ch) for ch in chunks) if c is not None]
        row["retrieved_chapters"] = chapters
        if q.category != "not_in_book":
            row["search_hit"] = search_hit(q, chapters)
            row["coverage"] = coverage(q, chapters)
        rows.append(row)

    return {"mode": mode, "rows": rows, "summary": summarize(rows), "cost_usd": cost}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per-category rates; answer_correct is a count so step gates can compare questions."""
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
        by_cat["ALL"].append(r)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    out = {}
    for cat, rs in by_cat.items():
        out[cat] = {
            "n": len(rs),
            "search_hit_rate": mean([r.get("search_hit") for r in rs]),
            "mean_coverage": mean([r.get("coverage") for r in rs]),
            "refusal_accuracy": mean([r.get("refusal_correct") for r in rs]),
            "answer_correct": sum(1 for r in rs if r.get("answer_correct")),
            "partial": sum(1 for r in rs if r.get("verdict") == "PARTIAL"),
            "degraded": sum(1 for r in rs if r.get("degraded")),
            "errors": sum(1 for r in rs if r.get("error")),
        }
    return out


def regrade_run(
    run: Dict[str, Any], questions: List[EvalQuestion], grader_llm: Any
) -> Dict[str, Any]:
    """Re-grades a saved full run's answers with the current grader (no new answers).

    Only answerable, non-degraded, non-refused answers are sent to the grader; other rows
    keep their scores. Returns a copy with new verdicts, summary and regrade_cost_usd.
    """
    by_id = {q.id: q for q in questions}
    rows, cost = [], 0.0
    for old in run["rows"]:
        row = dict(old)
        q = by_id.get(row["id"])
        answer = row.get("answer")
        gradable = (
            q is not None and answer is not None and not row.get("error")
            and not row.get("degraded") and q.category != "not_in_book"
            and not is_refusal(answer)
        )
        if gradable:
            row["verdict"] = grade_verdict(grader_llm, q, answer)
            row["answer_correct"] = row["verdict"] == "CORRECT"
            cost += usage_cost(getattr(grader_llm, "last_usage", None))
        rows.append(row)
    return dict(run, rows=rows, summary=summarize(rows), regrade_cost_usd=cost)

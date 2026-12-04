"""Scores the RAG pipeline against data/eval/questions.json.

Usage:
    python scripts/eval_answers.py --mode search --label baseline   # free, retrieval only
    python scripts/eval_answers.py --mode full --label baseline     # answers + grading (paid)
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from backend.evaluation.config import (  # noqa: E402
    DEFAULT_PACE_S,
    GRADER_MODEL,
    QUESTIONS_PATH,
    RUNS_DIR,
)
from backend.evaluation.dataset import load_questions  # noqa: E402
from backend.evaluation.runner import run_eval  # noqa: E402


def build_pipeline(mode: str, rerank: bool = True, plan: bool = True, data_dir=None):
    """Builds the same retriever/engine the API uses, plus the grader for full runs."""
    from backend.api.main import build_rag_engine

    api_key = os.environ.get("GROQ_EVAL_API_KEY") or os.environ.get("GROQ_API_KEY")
    engine = build_rag_engine(api_key=api_key if mode == "full" else None,
                              with_llm=(mode == "full"), with_reranker=rerank,
                              with_cache=False, with_planner=plan,
                              data_dir=data_dir)
    grader = None
    if mode == "full":
        from backend.generation.groq_provider import GroqProvider
        grader = GroqProvider(model_name=GRADER_MODEL, api_key=api_key, max_tokens=400)
    return engine, grader


def total_spent() -> float:
    """Sum of cost_usd over every saved run."""
    return sum(json.loads(p.read_text()).get("cost_usd", 0.0) for p in RUNS_DIR.glob("*.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["search", "full"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--no-rerank", action="store_true", help="Skip the cross-encoder.")
    parser.add_argument("--no-plan", action="store_true", help="Skip broad-question planning.")
    parser.add_argument("--top-k", type=int, default=None, help="Passages per question.")
    parser.add_argument("--data-dir", default=None,
                        help="Index folder to score instead of data/ (e.g. data/baseline).")
    parser.add_argument("--pace", type=float, default=None,
                        help=f"Seconds between questions in full mode (default {DEFAULT_PACE_S}).")
    args = parser.parse_args()

    load_dotenv()
    questions = load_questions(str(QUESTIONS_PATH))
    engine, grader = build_pipeline(args.mode, rerank=not args.no_rerank, plan=not args.no_plan,
                                   data_dir=args.data_dir)
    kwargs = {"top_k": args.top_k} if args.top_k else {}
    if args.mode == "full":
        kwargs["pace_s"] = DEFAULT_PACE_S if args.pace is None else args.pace
    result = run_eval(questions, engine.retriever, engine, grader, mode=args.mode, **kwargs)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    result["label"] = args.label
    out = RUNS_DIR / f"{stamp}_{args.label}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print(f"\n{'category':<13}{'n':>4}{'hit':>8}{'cover':>8}{'refuse':>8}{'correct':>9}")
    for cat, s in sorted(result["summary"].items(), key=lambda kv: kv[0] == "ALL"):
        print(f"{cat:<13}{s['n']:>4}{str(s['search_hit_rate']):>8}"
              f"{str(s['mean_coverage']):>8}{str(s['refusal_accuracy']):>8}"
              f"{s['answer_correct']:>9}")
    all_ = result["summary"].get("ALL", {})
    if all_.get("errors") or all_.get("degraded"):
        print(f"\nWARNING: {all_.get('errors', 0)} errors, {all_.get('degraded', 0)} degraded "
              "answers (not counted correct). Re-run before using this for a step gate.")
    print(f"\nThis run: ${result['cost_usd']:.4f}   All runs so far: ${total_spent():.4f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()

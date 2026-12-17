"""Re-grades a saved full evaluation run with the current grader (no new answers).

Usage:
    python scripts/regrade_run.py data/eval/runs/<run>.json
Writes <run>_regraded.json next to it and prints the category table.
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from backend.evaluation.config import GRADER_MODEL, QUESTIONS_PATH  # noqa: E402
from backend.evaluation.dataset import load_questions  # noqa: E402
from backend.evaluation.runner import regrade_run  # noqa: E402
from backend.generation.providers import eval_api_key, make_llm  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    src = Path(sys.argv[1])
    run = json.loads(src.read_text())
    if run.get("mode") != "full":
        sys.exit("Only full runs have answers to re-grade.")
    grader = make_llm(GRADER_MODEL, max_tokens=400, api_key=eval_api_key())
    out = regrade_run(run, load_questions(str(QUESTIONS_PATH)), grader)
    out["label"] = f"{run.get('label', src.stem)}-regraded"
    dst = src.with_name(src.stem + "_regraded.json")
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"{'category':<13}{'n':>4}{'correct':>9}{'partial':>9}")
    for cat, s in sorted(out["summary"].items(), key=lambda kv: kv[0] == "ALL"):
        print(f"{cat:<13}{s['n']:>4}{s['answer_correct']:>9}{s['partial']:>9}")
    print(f"Re-grade cost: ${out['regrade_cost_usd']:.4f}   Saved: {dst}")


if __name__ == "__main__":
    main()

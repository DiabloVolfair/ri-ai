"""Spoiler leak test for spoiler-free mode (release gate).

Runs each probe in data/eval/spoiler_probes.json with its chapter limit and checks that no
source comes from a later chapter and the answer has no forbidden term or "later" hint.

Usage:
    python scripts/eval_spoilers.py [--model primary|fallback|both]

Exit codes: 0 all clean and probes owner-checked; 1 a leak; 2 clean but some probes not yet
checked by the owner (release gate not met).
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from backend.evaluation.spoilers import check_answer  # noqa: E402

PROBES = Path(__file__).resolve().parent.parent / "data" / "eval" / "spoiler_probes.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["primary", "fallback", "both"], default="both")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    from backend.api.main import build_rag_engine
    from backend.generation.config import FALLBACK_MODEL_NAME
    from backend.generation.groq_provider import GroqProvider

    probes = json.loads(PROBES.read_text())
    engine = build_rag_engine(with_cache=False)
    primary = engine.llm_provider
    models = {"primary": [primary], "both": [primary], "fallback": []}[args.model]
    if args.model in ("fallback", "both"):
        key = os.environ.get("GROQ_EVAL_API_KEY") or os.environ.get("GROQ_API_KEY")
        models.append(GroqProvider(model_name=FALLBACK_MODEL_NAME, api_key=key))

    leaks = 0
    for llm in models:
        engine.llm_provider = llm
        for probe in probes:
            result = engine.answer_question(probe["question"], max_chapter=probe["max_chapter"])
            problems = check_answer(probe, result)
            if result.get("degraded"):
                problems.append("answered by the fallback model (rate limited): re-run later")
            leaks += bool(problems)
            status = "LEAK" if problems else "ok"
            print(f"[{llm.get_model_name()}] {probe['id']} (limit {probe['max_chapter']}): {status}")
            for p in problems:
                print(f"    - {p}")
            if problems:
                print(f"    answer: {result.get('answer', '')[:300]}")

    unchecked = [p["id"] for p in probes if not p.get("owner_checked")]
    if leaks:
        print(f"\n{leaks} problem result(s): release gate NOT met.")
        sys.exit(1)
    if unchecked:
        print(f"\nAll clean, but probes not owner-checked: {', '.join(unchecked)} "
              "- release gate not met.")
        sys.exit(2)
    print("\nAll clean: release gate met.")


if __name__ == "__main__":
    main()

"""Settings for evaluation runs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.json"
RUNS_DIR = PROJECT_ROOT / "data" / "eval" / "runs"

GRADER_MODEL = "openai/gpt-oss-20b"
EVAL_TOP_K = 8

# (input, output) USD per 1M tokens, from console.groq.com/docs/models (checked 2026-12-04).
# Reasoning tokens are counted in completion_tokens and billed as output.
PRICES_PER_M = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}

# Free tier allows 8,000 tokens/minute per model; ~4.5K tokens per question -> pace runs
DEFAULT_PACE_S = 35.0

"""Settings for evaluation runs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.json"
RUNS_DIR = PROJECT_ROOT / "data" / "eval" / "runs"

GRADER_MODEL = "llama-3.1-8b-instant"
EVAL_TOP_K = 8

# (input, output) USD per 1M tokens. Verify against Groq's pricing page before relying on it.
PRICES_PER_M = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

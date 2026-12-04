"""Loading and validating the evaluation question set."""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

CATEGORIES = ("exact_name", "character", "event", "broad", "not_in_book")
_REQUIRED = ("id", "question", "category", "reference_answer", "expected_chapters")


@dataclass
class EvalQuestion:
    """One evaluation question with its reference answer and expected chapters."""

    id: str
    question: str
    category: str
    reference_answer: str
    expected_chapters: List[int]
    arcs: Optional[Dict[str, List[int]]] = None
    pending_full_book: bool = False


def load_questions(path: str) -> List[EvalQuestion]:
    """Loads questions from a JSON list, raising ValueError naming any invalid entry."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    questions = []
    for entry in raw:
        qid = entry.get("id", "<no id>")
        missing = [k for k in _REQUIRED if k not in entry]
        if missing:
            raise ValueError(f"Question {qid} is missing fields: {', '.join(missing)}")
        if entry["category"] not in CATEGORIES:
            raise ValueError(f"Question {qid} has unknown category '{entry['category']}'")
        questions.append(
            EvalQuestion(
                id=qid,
                question=entry["question"],
                category=entry["category"],
                reference_answer=entry["reference_answer"],
                expected_chapters=list(entry["expected_chapters"]),
                arcs=entry.get("arcs"),
                pending_full_book=bool(entry.get("pending_full_book", False)),
            )
        )
    return questions

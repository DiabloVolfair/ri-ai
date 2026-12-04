"""Spoiler leak checks for chapter-limited answers."""

from typing import Any, Dict, List

from backend.evaluation.runner import chapter_of

# Wording that hints more is coming (forbidden in limited answers: "never hint")
HINT_PHRASES = (
    "later in the book", "in later chapters", "will eventually", "later on", "spoiler",
    "not yet revealed", "as of chapter",
)


def check_answer(probe: Dict[str, Any], result: Dict[str, Any]) -> List[str]:
    """Problems with a limited answer: late sources, forbidden terms, hint phrases. [] = clean."""
    limit = probe["max_chapter"]
    problems = []
    for chunk in result.get("retrieved_chunks", []):
        chapter = chapter_of(chunk)
        if chapter is not None and chapter > limit:
            problems.append(f"source {chunk.get('chunk_id')} is from chapter {chapter} > {limit}")
    answer = (result.get("answer") or "").lower()
    for term in probe.get("forbidden", []):
        if term.lower() in answer:
            problems.append(f"forbidden term '{term}' in answer")
    for phrase in HINT_PHRASES:
        if phrase in answer:
            problems.append(f"hint phrase '{phrase}' in answer")
    return problems

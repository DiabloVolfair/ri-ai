"""Sanity checks on extracted chapters before the rest of the pipeline runs."""

from typing import Any, Dict, List


def validate_chapter_sequence(chapters: List[Dict[str, Any]]) -> List[str]:
    """Problems with chapter numbering: empty book, duplicates, wrong order, gaps.

    Side stories must be numbered after the last main chapter so the sequence stays
    1..N with no gaps (the spoiler filter relies on it).

    Returns:
        List[str]: Human-readable problems; empty when the sequence is clean.
    """
    if not chapters:
        return ["No chapters were extracted."]

    numbers = [int(c["chapter_number"]) for c in chapters]
    problems = []
    seen, dupes = set(), set()
    for n in numbers:
        if n in seen:
            dupes.add(n)
        seen.add(n)
    if dupes:
        problems.append(f"Duplicate chapter numbers: {sorted(dupes)}")
    if any(b <= a for a, b in zip(numbers, numbers[1:]) if a not in dupes):
        problems.append("Chapters are not in increasing order.")
    missing = sorted(set(range(1, max(numbers) + 1)) - seen)
    if missing:
        shown = ", ".join(map(str, missing[:20])) + (" ..." if len(missing) > 20 else "")
        problems.append(f"Missing chapter numbers ({len(missing)}): {shown}")
    return problems

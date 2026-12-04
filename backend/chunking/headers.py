"""Context headers for chunks: chapter title plus the named characters/things in the text.

The header is prepended to a chunk's text for embedding and keyword search only; the
displayed chunk content stays unchanged.
"""

import re
from collections import Counter
from typing import Iterable, List, Set

# Capitalised words that start sentences or clauses and are never part of a name
_STOP = {
    "A", "An", "And", "As", "At", "But", "By", "For", "From", "He", "Her", "His", "How", "I",
    "If", "In", "It", "Its", "My", "No", "Not", "Now", "Of", "Oh", "On", "Or", "She", "So",
    "That", "The", "Their", "Then", "There", "These", "They", "This", "Those", "To", "We",
    "What", "When", "Where", "While", "Who", "Why", "With", "Yes", "You", "Your",
}
_CAP_RUN = re.compile(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b")
_MAX_NAME_WORDS = 4


def _runs(text: str) -> Iterable[List[str]]:
    """Yields runs of capitalised words with leading stop words removed."""
    for m in _CAP_RUN.finditer(text):
        words = m.group(0).split()
        while words and words[0] in _STOP:
            words = words[1:]
        if words:
            yield words


def build_character_lexicon(
    texts: Iterable[str], seed_names: List[str], min_count: int = 30
) -> Set[str]:
    """Seed names plus capitalised 2–3 word names seen at least min_count times."""
    counts: Counter = Counter()
    for text in texts:
        for words in _runs(text):
            if 2 <= len(words) <= 3:
                counts[" ".join(words)] += 1
    found = {name for name, n in counts.items() if n >= min_count}
    return found | {s.strip() for s in seed_names if s.strip()}


def characters_in(text: str, lexicon: Set[str], limit: int = 5) -> List[str]:
    """Lexicon names in text, most frequent first (ties by first appearance)."""
    counts: Counter = Counter()
    first_seen = {}
    position = 0
    for words in _runs(text):
        i = 0
        while i < len(words):
            for size in range(min(_MAX_NAME_WORDS, len(words) - i), 0, -1):
                name = " ".join(words[i : i + size])
                if name in lexicon:
                    counts[name] += 1
                    first_seen.setdefault(name, position)
                    position += 1
                    i += size
                    break
            else:
                i += 1
    ranked = sorted(counts, key=lambda n: (-counts[n], first_seen[n]))
    return ranked[:limit]


def build_header(chapter_title: str, names: List[str]) -> str:
    """'<title>. Characters: A, B.' or '<title>.' when there are no names."""
    title = chapter_title.strip().rstrip(".")
    if not names:
        return f"{title}."
    return f"{title}. Characters: {', '.join(names)}."

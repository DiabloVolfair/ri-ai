"""Routes questions and splits broad ones into smaller search queries (small model)."""

import json
import re
from typing import List, Optional

from backend.generation.llm_provider import LLMProvider

MAX_SUBQUERIES = 4

_PROMPT = (
    "You help search the 2,000+ chapter novel 'Reverend Insanity'.\n"
    "Decide if the question is SIMPLE (one fact, one scene, one character description) or "
    "BROAD (how something changed over time, a summary across many chapters or arcs, a "
    "comparison).\n"
    "For a BROAD question, write 2 to 4 short search queries that together cover it, e.g. "
    "split by period of the story or by sub-topic. Use the names from the question.\n"
    'Reply with JSON only: {{"broad": true|false, "subqueries": ["...", "..."]}}\n\n'
    "Question: {question}"
)
_JSON = re.compile(r"\{.*\}", re.DOTALL)


class QueryPlanner:
    """One small-model call per question; [] means 'answer by the simple path'."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.last_usage: Optional[dict] = None

    def plan(self, question: str) -> List[str]:
        """2–4 sub-queries for a broad question, else []. Never raises on bad output or limits."""
        self.last_usage = None
        try:
            text = self.llm.generate(_PROMPT.format(question=question))
        except Exception:  # planning is optional: any failure means "use the simple path"
            return []
        self.last_usage = getattr(self.llm, "last_usage", None)

        match = _JSON.search(text or "")
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        if not isinstance(data, dict) or data.get("broad") is not True:
            return []
        subqueries = [
            s.strip() for s in data.get("subqueries", []) if isinstance(s, str) and s.strip()
        ][:MAX_SUBQUERIES]
        return subqueries if len(subqueries) >= 2 else []

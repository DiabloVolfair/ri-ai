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

        data = _parse_plan(text or "")
        if not isinstance(data, dict) or data.get("broad") is not True:
            return []
        subqueries = [
            s.strip() for s in data.get("subqueries", []) if isinstance(s, str) and s.strip()
        ][:MAX_SUBQUERIES]
        return subqueries if len(subqueries) >= 2 else []


_BROAD_TRUE = re.compile(r'"broad"\s*:\s*true')
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _parse_plan(text: str) -> Optional[dict]:
    """Parses the planner JSON; repairs small slips (e.g. a missing ']') seen from gpt-oss."""
    match = _JSON.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        pass
    body = match.group(0)
    if not _BROAD_TRUE.search(body) or '"subqueries"' not in body:
        return None
    after = body.split('"subqueries"', 1)[1]
    return {"broad": True, "subqueries": _STRING.findall(after)}

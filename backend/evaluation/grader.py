"""LLM-based grading of generated answers against reference answers."""

import re

from backend.evaluation.dataset import EvalQuestion
from backend.generation.llm_provider import LLMProvider

VERDICTS = ("CORRECT", "PARTIAL", "INCORRECT")

_PROMPT = (
    "You grade answers about the novel 'Reverend Insanity'.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Candidate answer: {answer}\n\n"
    "The reference is a MINIMUM: it lists the key facts a good answer must contain. It is "
    "not a complete description, so the candidate will often say more.\n"
    "Rules:\n"
    "1. Find the key facts in the reference (usually 1-3) and check whether the candidate "
    "states each one, in any words.\n"
    "2. Never mark an answer down for extra details that the reference does not mention. "
    "You cannot tell from the reference whether such details are true, so ignore them.\n"
    "3. Only a statement that cannot be true at the same time as the reference counts as a "
    "contradiction (e.g. reference 'younger twin', candidate 'older brother').\n"
    "Verdicts:\n"
    "- CORRECT: every key fact is present and nothing contradicts the reference.\n"
    "- PARTIAL: at least one key fact is present, at least one is missing, and nothing "
    "contradicts the reference.\n"
    "- INCORRECT: no key fact is present, or the candidate contradicts the reference, or it "
    "says the answer is not in the book.\n"
    "Example: reference 'Fang Yuan's younger twin with A grade talent'; candidate 'He is Fang "
    "Yuan's younger twin, an A-grade talent who later becomes a rank-five Gu Master' -> "
    "CORRECT (the rank detail is extra, not a contradiction).\n"
    "Reply with the verdict word first (CORRECT, PARTIAL or INCORRECT), then one short "
    "reason naming any missing key fact or contradiction."
)
_VERDICT = re.compile(r"\b(CORRECT|PARTIAL|INCORRECT)\b")


def grade_verdict(llm: LLMProvider, q: EvalQuestion, answer: str) -> str:
    """CORRECT, PARTIAL or INCORRECT; the first verdict word in the reply wins."""
    reply = llm.generate(
        _PROMPT.format(question=q.question, reference=q.reference_answer, answer=answer)
    )
    match = _VERDICT.search((reply or "").upper())
    return match.group(1) if match else "INCORRECT"


def grade_answer(llm: LLMProvider, q: EvalQuestion, answer: str) -> bool:
    """True only for a CORRECT verdict."""
    return grade_verdict(llm, q, answer) == "CORRECT"

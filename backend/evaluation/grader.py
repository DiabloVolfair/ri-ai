"""LLM-based grading of generated answers against reference answers."""

from backend.evaluation.dataset import EvalQuestion
from backend.generation.llm_provider import LLMProvider

_PROMPT = (
    "You grade answers about the novel 'Reverend Insanity'.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Candidate answer: {answer}\n\n"
    "Is the candidate answer factually consistent with the reference and does it answer the "
    "question? Extra correct detail is fine; missing the main point or contradicting the "
    "reference is not. Reply with one word first: CORRECT or INCORRECT."
)


def grade_answer(llm: LLMProvider, q: EvalQuestion, answer: str) -> bool:
    """Returns True when the grader model's first word is CORRECT."""
    verdict = llm.generate(
        _PROMPT.format(question=q.question, reference=q.reference_answer, answer=answer)
    )
    words = verdict.strip().split()
    return bool(words) and words[0].strip(".:,-").upper() == "CORRECT"

"""Logic to construct context-grounded prompt templates for LLM answer generation."""

from typing import Any, Dict, List, Optional

from backend.generation.config import FALLBACK_SENTENCE, limited_fallback


class PromptBuilder:
    """Formats retrieved book chunks and builds strict grounded instruction templates."""

    def build(
        self, chunks: List[Dict[str, Any]], query: str, max_chapter: Optional[int] = None
    ) -> str:
        """Constructs a prompt string with strict context grounding and query details.

        Args:
            chunks: List of retrieved context chunks returned from Retriever.
            query: The user's query/question string.
            max_chapter: Reader's chapter limit (spoiler-free mode); None = whole book.

        Returns:
            str: Completed structured prompt.
        """
        # Format the retrieved context blocks
        context_blocks = []
        for res in chunks:
            chunk_id = res.get("chunk_id", "Unknown ID")
            content = res.get("content", "").strip()
            metadata = res.get("metadata", {})
            chapter_title = metadata.get("chapter_title", "Unknown Chapter")
            book_id = metadata.get("book_id", "reverend_insanity")

            block = (
                f"Source ID: {chunk_id}\n"
                f"Book: {book_id}\n"
                f"Chapter: {chapter_title}\n"
                f"Content:\n{content}\n"
                f"---"
            )
            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks)

        # Build prompt using a clear structure instructing the LLM
        if max_chapter is None:
            rule_2 = (
                "2. Answer whatever the passages support. If they cover only part of the question, "
                "answer that part and say clearly which part the passages do not cover. Reply with "
                f"exactly \"{FALLBACK_SENTENCE}\" and nothing else only when none of the passages "
                "is relevant to the question.\n"
            )
            rule_5 = ""
        else:
            # Spoiler-free mode: never mention gaps or later events (no hints of any kind)
            rule_2 = (
                "2. Answer only what the passages support, without mentioning what they leave out. "
                f"Reply with exactly \"{limited_fallback(max_chapter)}\" and nothing else when none "
                "of the passages is relevant to the question.\n"
            )
            rule_5 = (
                f"5. The reader has only read up to chapter {max_chapter}. Do not mention, imply or "
                "speculate about events, outcomes, deaths, identities, ranks or relationships "
                "beyond these passages, even if you know the novel, and do not say that more "
                "happens later.\n"
            )

        prompt = (
            "You are a precise, context-grounded assistant for the novel 'Reverend Insanity'.\n"
            "Answer the user's question using ONLY the passages between [START OF CONTEXT] and "
            "[END OF CONTEXT].\n\n"
            "Rules:\n"
            "1. Use only the passages. Do not add outside knowledge about the novel.\n"
            f"{rule_2}"
            "3. Cite every fact with its passage id in square brackets, e.g. [RI-0001-005], at "
            "the end of the sentence that uses it.\n"
            "4. Name characters explicitly instead of using a pronoun whenever the passages "
            "could make 'he' or 'she' ambiguous.\n"
            f"{rule_5}\n"
            "[START OF CONTEXT]\n"
            f"{context_str}\n"
            "[END OF CONTEXT]\n\n"
            f"User Question: {query}\n\n"
            "Grounded Answer:"
        )

        return prompt

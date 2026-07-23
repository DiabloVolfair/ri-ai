"""Logic to construct context-grounded prompt templates for LLM answer generation."""

from typing import Any, Dict, List


class PromptBuilder:
    """Formats retrieved book chunks and builds strict grounded instruction templates."""

    def build(self, chunks: List[Dict[str, Any]], query: str) -> str:
        """Constructs a prompt string with strict context grounding and query details.

        Args:
            chunks: List of retrieved context chunks returned from Retriever.
            query: The user's query/question string.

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
        prompt = (
            f"You are a highly precise, context-grounded AI assistant specializing in the novel 'Reverend Insanity'.\n"
            f"Your task is to answer the user's question relying ONLY on the text segments provided under [START OF CONTEXT] and [END OF CONTEXT].\n\n"
            f"Strict Constraints:\n"
            f"1. Base your answer strictly on the provided context. Do not make assumptions, extend details, or use any external knowledge about the novel.\n"
            f"2. If the context does not contain enough information to answer the question, or if you are in doubt, you MUST respond with exactly this sentence and nothing else: \"I could not find this in the book\".\n"
            f"3. You must include inline citations. Whenever you state a fact derived from a specific context block, append the citation formatted exactly as [chunk_id] (e.g. [RI-0001-005]) at the end of the sentence or statement referencing it.\n\n"
            f"[START OF CONTEXT]\n"
            f"{context_str}\n"
            f"[END OF CONTEXT]\n\n"
            f"User Question: {query}\n\n"
            f"Grounded Answer:"
        )

        return prompt

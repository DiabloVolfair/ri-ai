"""Preprocessing class and functions for cleaning and normalizing knowledge bases."""

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

# Character translation map for removing corrupted, invisible, or layout control characters.
# Leaves valid Unicode punctuation (like curly quotes, em-dashes, ellipses) intact.
CORRUPTED_CHAR_MAP = {
    "\xa0": " ",       # Non-breaking space
    "\u202f": " ",      # Narrow no-break space
    "\u2009": " ",      # Thin space
    "\u3000": " ",      # Ideographic space (Japanese/Chinese space)
    "\u200b": "",       # Zero-width space
    "\u200c": "",       # Zero-width joiner
    "\u200d": "",       # Zero-width joiner
    "\u200e": "",       # Left-to-right mark
    "\u200f": "",       # Right-to-left mark
    "\xad": "",         # Soft hyphen
}


def normalize_newlines(text: str) -> str:
    """Normalize line endings to standard Unix LF.

    Args:
        text: The source text string.

    Returns:
        str: The text with normalized line endings.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def remove_corrupted_characters(text: str) -> str:
    """Remove or replace corrupted, invisible, or layout control characters.

    Standard Unicode punctuation, smart quotes, dashes, and ellipses are preserved.

    Args:
        text: The source text string.

    Returns:
        str: The text without corrupted characters.
    """
    return text.translate(str.maketrans(CORRUPTED_CHAR_MAP))


def normalize_whitespace(text: str) -> str:
    """Normalize horizontal space sequences and remove redundant vertical lines.

    Preserves paragraph boundaries (double newlines) and removes consecutive blank lines.

    Args:
        text: The source text string.

    Returns:
        str: Cleaned text with normalized whitespace.
    """
    # Split text into paragraphs by blank lines (one or more blank lines)
    paragraphs = re.split(r"\n\s*\n", text)

    cleaned_paragraphs = []
    for p in paragraphs:
        # Replace multiple spaces or tabs with a single space
        p_clean = re.sub(r"[ \t]+", " ", p)
        # Trim leading and trailing whitespace from the paragraph
        p_clean = p_clean.strip()
        if p_clean:
            cleaned_paragraphs.append(p_clean)

    return "\n\n".join(cleaned_paragraphs)


def clean_text(text: str) -> str:
    """Perform full text cleaning: newlines, corrupted characters, and whitespaces.

    Args:
        text: The source text string.

    Returns:
        str: Preprocessed clean text.
    """
    if not text:
        return ""
    text = normalize_newlines(text)
    text = remove_corrupted_characters(text)
    text = normalize_whitespace(text)
    return text


class KnowledgeCleaner:
    """Preprocessor for cleaning a chapter-based knowledge base.

    This class cleans content text, updates word and character counts, validates the
    resulting structure, and appends a pipeline processing history.
    """

    def __init__(self, data: Dict[str, Any], input_file_name: str = "chapters.json") -> None:
        """Initialize the cleaner with book data and source file tracking.

        Args:
            data: The parsed dictionary of the book extraction JSON.
            input_file_name: The name of the input file processed (default: 'chapters.json').
        """
        self.data = data
        self.input_file_name = input_file_name

    def clean(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Clean all chapters and update metadata and processing history.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: A tuple containing:
                - The updated data dictionary (ready for saving).
                - A dictionary containing validation report metrics.
        """
        chapters = self.data.get("chapters", [])
        total_chapters = len(chapters)
        modified_chapters = 0

        # Sum of words and characters before cleaning
        total_words_before = 0
        total_characters_before = 0

        for chapter in chapters:
            metadata = chapter.get("metadata", {})
            total_words_before += metadata.get("word_count", 0)
            total_characters_before += metadata.get("character_count", 0)

            original_content = chapter.get("clean_content", "")
            cleaned_content = clean_text(original_content)

            if cleaned_content != original_content:
                modified_chapters += 1
                chapter["clean_content"] = cleaned_content

            # Calculate and update new metrics
            word_count = len(cleaned_content.split())
            character_count = len(cleaned_content)
            
            if "metadata" not in chapter:
                chapter["metadata"] = {}
            chapter["metadata"]["word_count"] = word_count
            chapter["metadata"]["character_count"] = character_count

        # Compute new global metrics
        total_words_after = sum(ch["metadata"]["word_count"] for ch in chapters)
        total_characters_after = sum(ch["metadata"]["character_count"] for ch in chapters)

        # Run validation checks on cleaned content
        seen_hashes = set()
        duplicate_chapters = 0
        empty_chapters = 0
        missing_titles = 0

        for chapter in chapters:
            content = chapter.get("clean_content", "")
            title = chapter.get("title", "")

            if not content.strip():
                empty_chapters += 1

            if not title.strip() or title == "Untitled Chapter":
                missing_titles += 1

            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                duplicate_chapters += 1
            seen_hashes.add(content_hash)

        is_valid = (
            total_chapters > 0
            and empty_chapters == 0
            and duplicate_chapters == 0
            and missing_titles == 0
        )

        # Update extraction metadata
        if "extraction_metadata" not in self.data:
            self.data["extraction_metadata"] = {}
        
        self.data["extraction_metadata"]["total_words"] = total_words_after
        self.data["extraction_metadata"]["total_characters"] = total_characters_after
        self.data["extraction_metadata"]["validation"] = {
            "is_valid": is_valid,
            "chapter_count": total_chapters,
            "empty_chapters": empty_chapters,
            "duplicate_chapters": duplicate_chapters,
            "missing_titles": missing_titles,
        }

        # Update/build processing history
        processing_history = self.data.get("processing_history", [])
        
        # If no history is present, initialize with the extraction stage if we have it
        if not processing_history:
            extracted_at = self.data["extraction_metadata"].get("extracted_at", "")
            book_meta = self.data.get("book", {})
            epub_file = book_meta.get("file_name", "ReverendInsanity.epub")
            
            processing_history.append({
                "stage": "knowledge_extraction",
                "timestamp": extracted_at,
                "version": "0.1.0",
                "input_file": epub_file
            })
            
        # Append current cleaning stage
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        processing_history.append({
            "stage": "knowledge_cleaning",
            "timestamp": now_iso,
            "version": "0.1.0",
            "input_file": self.input_file_name
        })
        
        self.data["processing_history"] = processing_history

        report = {
            "chapters_processed": total_chapters,
            "chapters_modified": modified_chapters,
            "total_words_before": total_words_before,
            "total_words_after": total_words_after,
            "total_characters_before": total_characters_before,
            "total_characters_after": total_characters_after,
            "validation_status": "PASS" if is_valid else "FAIL",
        }

        return self.data, report

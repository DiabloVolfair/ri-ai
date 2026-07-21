"""Data models and custom exception definitions for the EPUB parser module."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


class EPUBParserError(Exception):
    """Base exception class for all EPUB parser errors."""


class EPUBFileNotFoundError(EPUBParserError):
    """Raised when the specified EPUB file does not exist."""


class EPUBParsingError(EPUBParserError):
    """Raised when an error occurs during EPUB content parsing or extraction."""


@dataclass
class ChapterMetadata:
    """Metadata attributes associated with a single chapter.

    Attributes:
        word_count: Total number of words in clean_content.
        character_count: Total number of characters in clean_content.
        chapter_number: Numerical identifier of the chapter.
        source: Source origin information (file name and EPUB item name).
    """

    word_count: int
    character_count: int
    chapter_number: int
    source: Dict[str, Any]


@dataclass
class Chapter:
    """Represents a single extracted chapter from an EPUB document.

    Attributes:
        id: Unique stable identifier (UUID string).
        chapter_number: The sequential or extracted numerical identifier of the chapter.
        title: The heading or extracted title of the chapter.
        raw_text: Unmodified raw extracted text/HTML content before cleaning.
        clean_content: Cleaned text content after formatting and tag removal.
        metadata: Detailed metrics and source metadata for the chapter.
    """

    id: str
    chapter_number: int
    title: str
    raw_text: str
    clean_content: str
    metadata: ChapterMetadata

    def to_dict(self) -> Dict[str, Any]:
        """Convert Chapter instance to a dictionary.

        Returns:
            Dict[str, Any]: Dictionary representation of the chapter.
        """
        return asdict(self)


@dataclass
class BookMetadata:
    """Metadata describing the source book publication.

    Attributes:
        title: Title of the publication.
        author: Author of the publication.
        language: Language code of the publication.
        file_name: Name of the source EPUB file.
    """

    title: str
    author: str
    language: str
    file_name: str


@dataclass
class ValidationResult:
    """Validation status and quality checks performed on extracted chapters.

    Attributes:
        is_valid: Boolean indicating if all quality checks passed without errors.
        chapter_count: Total number of extracted chapters.
        empty_chapters: Count of chapters containing empty content.
        duplicate_chapters: Count of duplicate content chapters detected.
        missing_titles: Count of chapters missing descriptive titles.
    """

    is_valid: bool
    chapter_count: int
    empty_chapters: int
    duplicate_chapters: int
    missing_titles: int


@dataclass
class ExtractionMetadata:
    """Metadata regarding the extraction run.

    Attributes:
        extracted_at: ISO-8601 formatted timestamp of extraction.
        total_chapters: Count of extracted chapters.
        total_words: Aggregated word count across all clean chapter contents.
        total_characters: Aggregated character count across all clean chapter contents.
        validation: Detailed validation results for the extraction run.
    """

    extracted_at: str
    total_chapters: int
    total_words: int
    total_characters: int
    validation: ValidationResult


@dataclass
class ExtractionResult:
    """Root data model encapsulating full book extraction output.

    Attributes:
        book: Book metadata details.
        extraction_metadata: Metadata and validation results of the extraction.
        chapters: List of extracted Chapter instances.
    """

    book: BookMetadata
    extraction_metadata: ExtractionMetadata
    chapters: List[Chapter]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the full extraction result into a root dictionary structure.

        Returns:
            Dict[str, Any]: Dictionary representation of the extraction output.
        """
        return asdict(self)

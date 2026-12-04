"""Data models and serialization structures for the chunking module."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ChunkMetadata:
    """Contains standard tracking properties for a chunk.

    Attributes:
        source_file: Name of the source book file.
        chapter_title: Title of the parent chapter.
        paragraph_count: Total number of paragraphs in the chunk.
        character_count: Total characters in the chunk content.
        word_count: Total words in the chunk content.
        start_paragraph: 0-based index of the first paragraph of this chunk.
        end_paragraph: 0-based index of the last paragraph of this chunk.
    """

    source_file: str
    chapter_title: str
    paragraph_count: int
    character_count: int
    word_count: int
    start_paragraph: int
    end_paragraph: int
    book_id: str = "reverend_insanity"


@dataclass
class Chunk:
    """Represents a single semantically segmented unit of text.

    Attributes:
        chunk_id: Stable identifier formatted as RI-XXXX-YYY.
        chapter_number: Numerical identifier of the chapter.
        chunk_index: 1-based sequential identifier of the chunk within the chapter.
        content: Cleaned text content of the chunk.
        content_hash: SHA-256 hash of the content prepended by 'sha256:'.
        chunk_type: Classified type (scene, dialogue, battle, monologue, description, mixed).
        estimated_tokens: Heuristic token count.
        boundary_reason: The reason for the split (scene_break, time_skip, location_change,
            dialogue_transition, monologue_transition, max_chunk_limit, chapter_end).
        confidence_score: Score representing split certainty (0.0 to 1.0).
        previous_chunk: Deterministic ID of the previous chunk or None.
        next_chunk: Deterministic ID of the next chunk or None.
        metadata: Detailed metrics and tracking details.
    """

    chunk_id: str
    chapter_number: int
    chunk_index: int
    content: str
    content_hash: str
    chunk_type: str
    estimated_tokens: int
    boundary_reason: str
    confidence_score: float
    previous_chunk: Optional[str]
    next_chunk: Optional[str]
    metadata: ChunkMetadata
    # Header + content, used for embedding and keyword search (content stays as displayed)
    embed_text: Optional[str] = None


@dataclass
class BookMetadata:
    """Metadata describing the source book publication (isolated from parser)."""

    title: str
    author: str
    language: str
    file_name: str


@dataclass
class ChunkingValidationResult:
    """Validation status and metrics of the chunking run.

    Attributes:
        is_valid: True if all checks passed.
        empty_chunks: Count of empty chunks.
        duplicated_content_chunks: Count of chunks with duplicate content hashes.
        missing_paragraphs: Count of missing paragraphs.
        orphan_chunks: Count of chunks disconnected from the main chain.
        broken_navigation_links: Count of chunks referencing non-existent neighbors.
    """

    is_valid: bool
    empty_chunks: int
    duplicated_content_chunks: int
    missing_paragraphs: int
    orphan_chunks: int
    broken_navigation_links: int


@dataclass
class ChunkingMetadata:
    """Metadata describing the chunking process and run statistics.

    Attributes:
        chunking_version: Version of the chunking algorithm used (e.g., '1.0.0').
        chunked_at: ISO timestamp of chunking.
        total_chapters: Total number of chapters chunked.
        total_chunks: Total number of chunks generated.
        average_chunk_words: Average word count per chunk.
        average_chunk_characters: Average character count per chunk.
        average_chunk_tokens: Average estimated token count per chunk.
        hash_algorithm: Permanent algorithm used (e.g., 'sha256').
        configuration: Dictionary of the settings used during generation.
        validation: Result of validation checks.
    """

    chunking_version: str
    chunked_at: str
    total_chapters: int
    total_chunks: int
    average_chunk_words: int
    average_chunk_characters: int
    average_chunk_tokens: int
    hash_algorithm: str
    configuration: Dict[str, Any]
    validation: ChunkingValidationResult


@dataclass
class ChunkingResult:
    """Root model for the chunking output file structure.

    Attributes:
        schema_version: Version identifier of the schema (e.g., '1.0.0').
        book: Book metadata details.
        chunking_metadata: Run metadata and configuration parameters.
        processing_history: List of pipeline stages executed on this dataset.
        chunks: Chronologically ordered list of Chunk instances.
    """

    schema_version: str
    book: BookMetadata
    chunking_metadata: ChunkingMetadata
    processing_history: List[Dict[str, Any]]
    chunks: List[Chunk]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the full chunking result into a dictionary structure.

        Returns:
            Dict[str, Any]: Dictionary representation of the chunking output.
        """
        return asdict(self)

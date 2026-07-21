"""Reusable EPUB parser for extracting structured chapter data from EPUB files."""

import hashlib
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Set, Tuple

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

from backend.parser.models import (
    BookMetadata,
    Chapter,
    ChapterMetadata,
    EPUBFileNotFoundError,
    EPUBParsingError,
    ExtractionMetadata,
    ExtractionResult,
    ValidationResult,
)

logger = logging.getLogger(__name__)


class EPUBParser:
    """Parses EPUB files and extracts chapters into structured Chapter objects.

    This parser works generically across standard EPUB specifications by following
    the publication spine, ignoring non-content elements (CSS, images, navigation, TOC),
    deduplicating pages via SHA-256 hashing, and calculating word and character metrics.
    """

    NON_CHAPTER_PATTERNS = (
        r"toc",
        r"nav",
        r"cover",
        r"titlepage",
        r"copyright",
        r"license",
        r"index",
        r"halftitle",
    )

    def __init__(self, file_path: str | Path) -> None:
        """Initialize the EPUBParser with the target file path.

        Args:
            file_path: Path to the EPUB file to parse.
        """
        self.file_path = Path(file_path)

    def parse(self) -> ExtractionResult:
        """Parse the EPUB file and return an ExtractionResult root object.

        Returns:
            ExtractionResult: Root object containing book metadata, extraction metadata,
                validation metrics, and extracted chapters.

        Raises:
            EPUBFileNotFoundError: If the input file does not exist.
            EPUBParsingError: If the file is not a valid EPUB or cannot be parsed.
        """
        if not self.file_path.exists():
            raise EPUBFileNotFoundError(f"EPUB file not found: {self.file_path}")

        try:
            book = epub.read_epub(str(self.file_path))
        except Exception as err:
            logger.error("Failed to read EPUB file %s: %s", self.file_path, err)
            raise EPUBParsingError(
                f"Could not read EPUB file '{self.file_path}': {err}"
            ) from err

        book_metadata = self._extract_book_metadata(book)
        items = self._get_reading_order_items(book)
        chapters: List[Chapter] = []
        seen_hashes: Set[str] = set()
        duplicate_count = 0

        for item in items:
            if self._is_non_chapter_item(item):
                logger.debug("Skipping non-chapter item: %s", item.get_name())
                continue

            raw_bytes = item.get_content()

            try:
                raw_text, title, clean_content = self._extract_title_and_content(raw_bytes)
            except Exception as err:
                logger.warning("Error processing item %s: %s", item.get_name(), err)
                continue

            if not clean_content:
                continue

            content_hash = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                logger.debug("Skipping duplicate content item: %s", item.get_name())
                duplicate_count += 1
                continue
            seen_hashes.add(content_hash)

            chapter_number = self._extract_chapter_number(title, len(chapters) + 1)
            word_count, character_count = self._calculate_metrics(clean_content)
            chapter_id = str(uuid.uuid4())

            chapter_meta = ChapterMetadata(
                word_count=word_count,
                character_count=character_count,
                chapter_number=chapter_number,
                source={
                    "file": self.file_path.name,
                    "item_name": item.get_name(),
                },
            )

            chapters.append(
                Chapter(
                    id=chapter_id,
                    chapter_number=chapter_number,
                    title=title,
                    raw_text=raw_text,
                    clean_content=clean_content,
                    metadata=chapter_meta,
                )
            )

        validation_result = self._validate_chapters(chapters, duplicate_count)
        total_words = sum(c.metadata.word_count for c in chapters)
        total_chars = sum(c.metadata.character_count for c in chapters)

        extraction_metadata = ExtractionMetadata(
            extracted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            total_chapters=len(chapters),
            total_words=total_words,
            total_characters=total_chars,
            validation=validation_result,
        )

        logger.info(
            "Successfully extracted %d chapters from %s", len(chapters), self.file_path
        )
        return ExtractionResult(
            book=book_metadata,
            extraction_metadata=extraction_metadata,
            chapters=chapters,
        )

    def _extract_book_metadata(self, book: epub.EpubBook) -> BookMetadata:
        """Extract publication metadata from EPUB Dublin Core fields.

        Args:
            book: Parsed EpubBook instance.

        Returns:
            BookMetadata: Extracted book metadata details.
        """
        title_meta = book.get_metadata("DC", "title")
        title = title_meta[0][0] if title_meta and title_meta[0] else self.file_path.stem

        author_meta = book.get_metadata("DC", "creator")
        author = author_meta[0][0] if author_meta and author_meta[0] else "Unknown Author"

        lang_meta = book.get_metadata("DC", "language")
        language = lang_meta[0][0] if lang_meta and lang_meta[0] else "en"

        return BookMetadata(
            title=title,
            author=author,
            language=language,
            file_name=self.file_path.name,
        )

    def _get_reading_order_items(self, book: epub.EpubBook) -> List[epub.EpubItem]:
        """Retrieve HTML/XHTML document items in presentation spine order.

        Args:
            book: Parsed EpubBook instance.

        Returns:
            List[epub.EpubItem]: List of document items in reading order.
        """
        doc_items: List[epub.EpubItem] = []

        if book.spine:
            for spine_entry in book.spine:
                item_id = spine_entry[0]
                item = book.get_item_with_id(item_id)
                if item and item.get_type() == ebooklib.ITEM_DOCUMENT:
                    doc_items.append(item)
        else:
            doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

        return doc_items

    def _is_non_chapter_item(self, item: epub.EpubItem) -> bool:
        """Determine if an item is a navigation page, TOC, cover, or front matter.

        Args:
            item: EPUB item to inspect.

        Returns:
            bool: True if the item should be excluded, False otherwise.
        """
        name = item.get_name().lower()
        item_id = item.get_id().lower() if item.get_id() else ""

        for pattern in self.NON_CHAPTER_PATTERNS:
            if re.search(pattern, name) or re.search(pattern, item_id):
                return True

        return False

    def _extract_title_and_content(self, raw_html: bytes) -> Tuple[str, str, str]:
        """Extract uncleaned raw text, title, and clean content body from raw HTML bytes.

        Args:
            raw_html: Raw HTML content bytes.

        Returns:
            Tuple[str, str, str]: Extracted tuple of (raw_text, title, clean_content).
        """
        raw_soup = BeautifulSoup(raw_html, "html.parser")
        raw_text = raw_soup.get_text().strip()

        clean_soup = BeautifulSoup(raw_html, "html.parser")

        # Remove CSS styles, scripts, images, navigation, and SVG elements
        for element in clean_soup(["style", "script", "nav", "img", "svg", "header", "footer"]):
            element.decompose()

        # Extract title from heading tags or fallback options
        heading = clean_soup.find(["h1", "h2", "h3", "h4"])
        if heading and heading.get_text(strip=True):
            title = heading.get_text(strip=True)
        elif clean_soup.title and clean_soup.title.string:
            title = clean_soup.title.string.strip()
        else:
            first_p = clean_soup.find("p")
            title = first_p.get_text(strip=True) if first_p else "Untitled Chapter"

        # Extract text body paragraphs
        paragraphs = [p.get_text().strip() for p in clean_soup.find_all("p") if p.get_text().strip()]
        if paragraphs:
            clean_content = "\n\n".join(paragraphs)
        else:
            clean_content = clean_soup.get_text(separator="\n\n").strip()

        return raw_text, title, clean_content

    def _extract_chapter_number(self, title: str, fallback_index: int) -> int:
        """Extract chapter number integer from chapter title or fallback to index.

        Args:
            title: Extracted chapter title.
            fallback_index: 1-based sequential index to use if parsing fails.

        Returns:
            int: Numerical chapter identifier.
        """
        match = re.search(r"(?:chapter|ch\.?)\s*(\d+)", title, re.IGNORECASE)
        if match:
            return int(match.group(1))

        # Fallback search for any isolated digit sequence in title
        num_match = re.search(r"\b(\d+)\b", title)
        if num_match:
            return int(num_match.group(1))

        return fallback_index

    def _calculate_metrics(self, content: str) -> Tuple[int, int]:
        """Calculate word count and character count for text content.

        Args:
            content: Chapter body text.

        Returns:
            Tuple[int, int]: Word count and character count tuple.
        """
        word_count = len(content.split())
        character_count = len(content)
        return word_count, character_count

    def _validate_chapters(
        self, chapters: List[Chapter], duplicate_count: int
    ) -> ValidationResult:
        """Validate extracted chapters against quality criteria.

        Args:
            chapters: List of extracted Chapter instances.
            duplicate_count: Number of duplicate content items skipped.

        Returns:
            ValidationResult: Validation metrics and overall validity flag.
        """
        chapter_count = len(chapters)
        empty_chapters = sum(1 for c in chapters if not c.clean_content.strip())
        missing_titles = sum(
            1 for c in chapters if not c.title.strip() or c.title == "Untitled Chapter"
        )
        is_valid = (
            (chapter_count > 0)
            and (empty_chapters == 0)
            and (duplicate_count == 0)
            and (missing_titles == 0)
        )

        return ValidationResult(
            is_valid=is_valid,
            chapter_count=chapter_count,
            empty_chapters=empty_chapters,
            duplicate_chapters=duplicate_count,
            missing_titles=missing_titles,
        )

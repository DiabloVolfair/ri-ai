"""EPUB parser package for RI-AI."""

from backend.parser.epub_parser import EPUBParser
from backend.parser.models import (
    Chapter,
    EPUBParserError,
    ExtractionResult,
)

__all__ = [
    "EPUBParser",
    "Chapter",
    "ExtractionResult",
    "EPUBParserError",
]

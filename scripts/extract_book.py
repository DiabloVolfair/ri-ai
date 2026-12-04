"""CLI script for extracting structured chapter JSON data from EPUB files."""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root directory to sys.path to enable backend package imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.parser.epub_parser import EPUBParser
from backend.parser.models import EPUBParserError
from backend.parser.validate import validate_chapter_sequence

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the EPUB book extraction CLI pipeline."""
    parser = argparse.ArgumentParser(
        description="Extract chapters from EPUB files into structured JSON format."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/ReverendInsanity.epub",
        help="Path to input EPUB file (default: data/ReverendInsanity.epub)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/chapters.json",
        help="Path to output JSON file (default: data/chapters.json)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    logger.info("Starting EPUB extraction for file: %s", input_path)

    try:
        epub_parser = EPUBParser(input_path)
        extraction_result = epub_parser.parse()

        # Convert ExtractionResult object to dictionary
        output_data = extraction_result.to_dict()

        # Refuse to write a book whose chapter numbering is broken (gaps, duplicates, order)
        problems = validate_chapter_sequence(output_data.get("chapters", []))
        if problems:
            for problem in problems:
                logger.error("Chapter sequence problem: %s", problem)
            logger.error("Not writing %s. Fix the source EPUB or the parser first.", output_path)
            sys.exit(1)
        last = output_data["chapters"][-1]
        logger.info("Chapter sequence OK: 1..%d (last: %s)", last["chapter_number"], last["title"])

        # Ensure destination folder exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        meta = extraction_result.extraction_metadata
        val = meta.validation

        logger.info("Extraction completed successfully!")
        logger.info("Book: %s | Author: %s", extraction_result.book.title, extraction_result.book.author)
        logger.info("Saved %d chapters to %s", meta.total_chapters, output_path)
        logger.info("Total words: %d | Total characters: %d", meta.total_words, meta.total_characters)
        logger.info(
            "Validation status: %s (Empty: %d | Duplicates: %d | Missing titles: %d)",
            "PASS" if val.is_valid else "FAIL",
            val.empty_chapters,
            val.duplicate_chapters,
            val.missing_titles,
        )

    except EPUBParserError as err:
        logger.error("EPUB Parser Error: %s", err)
        sys.exit(1)
    except Exception as err:
        logger.error("Unexpected error during extraction: %s", err, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

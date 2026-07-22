"""Script to execute the knowledge cleaning pipeline on the extracted chapters."""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root directory to sys.path to enable backend package imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.preprocessing.cleaner import KnowledgeCleaner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run the cleaning pipeline CLI."""
    parser = argparse.ArgumentParser(
        description="Clean and normalize extracted book chapters."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/chapters.json",
        help="Path to input chapters JSON file (default: data/chapters.json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/cleaned_chapters.json",
        help="Path to output cleaned chapters JSON file (default: data/cleaned_chapters.json)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    logger.info("Loading chapters data from: %s", input_path)

    if not input_path.exists():
        logger.error("Input file does not exist: %s", input_path)
        sys.exit(1)

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        logger.info("Initializing KnowledgeCleaner...")
        cleaner = KnowledgeCleaner(data, input_file_name=input_path.name)
        
        logger.info("Executing cleaning pipeline...")
        cleaned_data, report = cleaner.clean()

        # Ensure destination folder exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Saving cleaned data to: %s", output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

        # Print the validation report summary in a clean format
        print("\n" + "=" * 50)
        print("          KNOWLEDGE CLEANING PIPELINE REPORT          ")
        print("=" * 50)
        print(f"Chapters Processed:        {report['chapters_processed']}")
        print(f"Chapters Modified:         {report['chapters_modified']}")
        print(f"Total Words Before:        {report['total_words_before']:,}")
        print(f"Total Words After:         {report['total_words_after']:,}")
        print(f"Total Characters Before:   {report['total_characters_before']:,}")
        print(f"Total Characters After:    {report['total_characters_after']:,}")
        print(f"Validation Status:         {report['validation_status']}")
        print("=" * 50 + "\n")

    except json.JSONDecodeError as err:
        logger.error("Failed to parse JSON file: %s", err)
        sys.exit(1)
    except Exception as err:
        logger.error("Unexpected error during cleaning: %s", err, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

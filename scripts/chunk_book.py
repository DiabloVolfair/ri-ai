"""Script to run the rule-based semantic chunking engine and validate the output."""

import argparse
from datetime import datetime, timezone
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add project root directory to sys.path to enable backend package imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.chunking.semantic_chunker import (
    RuleBasedSemanticChunker,
    generate_content_hash,
    merge_tiny_chunks,
)
from backend.chunking.models import (
    BookMetadata,
    ChunkingMetadata,
    ChunkingResult,
    ChunkingValidationResult,
)
from backend.chunking import config
from backend.chunking.headers import build_character_lexicon, build_header, characters_in

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_validation(
    original_data: Dict[str, Any],
    chunks: List[Any]
) -> ChunkingValidationResult:
    """Perform strict quality validation on generated chunks.

    Args:
        original_data: Dict representation of cleaned_chapters.json.
        chunks: List of generated Chunk instances.

    Returns:
        ChunkingValidationResult: Validated outcomes and metrics.
    """
    empty_chunks = 0
    duplicated_content_chunks = 0
    missing_paragraphs = 0
    orphan_chunks = 0
    broken_navigation_links = 0

    chunk_id_set = {c.chunk_id for c in chunks}
    seen_hashes = set()
    seen_by_hash: Dict[str, List[Any]] = {}

    # 1. No empty chunks & no duplicated content hashes
    for c in chunks:
        if not c.content.strip():
            empty_chunks += 1
        # The novel itself repeats some passages across chapters; only a repeat inside one
        # chapter indicates a chunking bug
        key = (c.chapter_number, c.content_hash)
        if key in seen_hashes:
            duplicated_content_chunks += 1
        elif any(h == c.content_hash for _, h in seen_by_hash.get(c.content_hash, [])):
            logger.warning("Chunk %s repeats text from another chapter (source repetition).",
                           c.chunk_id)
        seen_hashes.add(key)
        seen_by_hash.setdefault(c.content_hash, []).append(key)

        # Content Hash Correctness Check
        expected_hash = generate_content_hash(c.content)
        if c.content_hash != expected_hash:
            logger.error("Content hash mismatch for chunk %s!", c.chunk_id)

    # 2. Navigation Consistency, Orphans, and Broken Links
    # Chunks are in linear order. Let's traverse and verify
    for i, c in enumerate(chunks):
        # Check broken links
        if c.previous_chunk and c.previous_chunk not in chunk_id_set:
            broken_navigation_links += 1
        if c.next_chunk and c.next_chunk not in chunk_id_set:
            broken_navigation_links += 1

        # Check orphans (isolated chunks that should be connected but aren't)
        # For a linear chain with > 1 chunks:
        # First chunk: previous_chunk is None
        # Last chunk: next_chunk is None
        # Middle chunks: both are not None
        if len(chunks) > 1:
            if i == 0:
                if c.previous_chunk is not None or c.next_chunk is None:
                    orphan_chunks += 1
            elif i == len(chunks) - 1:
                if c.previous_chunk is None or c.next_chunk is not None:
                    orphan_chunks += 1
            else:
                if c.previous_chunk is None or c.next_chunk is None:
                    orphan_chunks += 1
        else:
            # Single chunk case
            if c.previous_chunk is not None or c.next_chunk is not None:
                orphan_chunks += 1

    # 3. Chapter paragraph coverage and order checks
    chapter_map = {ch["chapter_number"]: ch for ch in original_data["chapters"]}
    chunks_by_chapter: Dict[int, List[Any]] = {}
    for c in chunks:
        chunks_by_chapter.setdefault(c.chapter_number, []).append(c)

    for ch_num, ch_data in chapter_map.items():
        original_paras = ch_data["clean_content"].split("\n\n")
        original_paras = [p for p in original_paras if p.strip()]

        ch_chunks = chunks_by_chapter.get(ch_num, [])
        # Verify sequential ordering
        ch_chunks.sort(key=lambda x: x.chunk_index)
        for idx, c in enumerate(ch_chunks):
            if c.chunk_index != idx + 1:
                logger.error(
                    "Non-sequential chunk index in chapter %d: index %d vs expected %d",
                    ch_num,
                    c.chunk_index,
                    idx + 1,
                )

        # Reconstruct paragraphs
        reconstructed_paras = []
        for c in ch_chunks:
            c_paras = c.content.split("\n\n")
            reconstructed_paras.extend([p for p in c_paras if p.strip()])

        if reconstructed_paras != original_paras:
            logger.error("Paragraph mismatch in Chapter %d!", ch_num)
            missing_paragraphs += abs(len(original_paras) - len(reconstructed_paras))

    is_valid = (
        empty_chunks == 0
        and duplicated_content_chunks == 0
        and missing_paragraphs == 0
        and orphan_chunks == 0
        and broken_navigation_links == 0
    )

    return ChunkingValidationResult(
        is_valid=is_valid,
        empty_chunks=empty_chunks,
        duplicated_content_chunks=duplicated_content_chunks,
        missing_paragraphs=missing_paragraphs,
        orphan_chunks=orphan_chunks,
        broken_navigation_links=broken_navigation_links,
    )


def main() -> None:
    """Run the rule-based chunking pipeline execution."""
    parser = argparse.ArgumentParser(
        description="Deterministic semantic chunking engine CLI."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/cleaned_chapters.json",
        help="Path to cleaned chapters JSON file (default: data/cleaned_chapters.json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/knowledge_chunks.json",
        help="Path to output knowledge chunks JSON file (default: data/knowledge_chunks.json)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    logger.info("Loading cleaned chapters from: %s", input_path)
    if not input_path.exists():
        logger.error("Input file does not exist: %s", input_path)
        sys.exit(1)

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            original_data = json.load(f)

        logger.info("Initializing RuleBasedSemanticChunker...")
        chunker = RuleBasedSemanticChunker()
        
        all_chunks = []
        chapters = original_data.get("chapters", [])
        source_file = original_data.get("book", {}).get("file_name", "ReverendInsanity.epub")

        logger.info("Chunking %d chapters...", len(chapters))
        for ch in chapters:
            ch_num = ch["chapter_number"]
            title = ch["title"]
            clean_content = ch["clean_content"]

            results = chunker.chunk_chapter(
                chapter_number=ch_num,
                title=title,
                clean_content=clean_content,
                source_file=source_file,
            )
            all_chunks.extend(merge_tiny_chunks(results, config.TINY_CHUNK_WORDS))

        logger.info("Connecting navigation links across %d chunks...", len(all_chunks))
        for i, c in enumerate(all_chunks):
            c.previous_chunk = all_chunks[i - 1].chunk_id if i > 0 else None
            c.next_chunk = all_chunks[i + 1].chunk_id if i < len(all_chunks) - 1 else None

        logger.info("Building context headers (chapter + characters)...")
        seed_path = Path(__file__).resolve().parent.parent / "data" / "characters_seed.txt"
        seeds = []
        if seed_path.exists():
            seeds = [
                line.strip() for line in seed_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
        lexicon = build_character_lexicon((c.content for c in all_chunks), seeds)
        logger.info("Name lexicon size: %d", len(lexicon))
        for c in all_chunks:
            header = build_header(c.metadata.chapter_title, characters_in(c.content, lexicon))
            c.embed_text = header + "\n\n" + c.content

        logger.info("Running strict validations...")
        validation_result = run_validation(original_data, all_chunks)

        # Statistics computation
        total_chunks = len(all_chunks)
        total_words = sum(c.metadata.word_count for c in all_chunks)
        total_chars = sum(c.metadata.character_count for c in all_chunks)
        total_tokens = sum(c.estimated_tokens for c in all_chunks)

        avg_words = int(total_words / total_chunks) if total_chunks > 0 else 0
        avg_chars = int(total_chars / total_chunks) if total_chunks > 0 else 0
        avg_tokens = int(total_tokens / total_chunks) if total_chunks > 0 else 0

        smallest_words = min(c.metadata.word_count for c in all_chunks) if all_chunks else 0
        largest_words = max(c.metadata.word_count for c in all_chunks) if all_chunks else 0

        smallest_chars = min(c.metadata.character_count for c in all_chunks) if all_chunks else 0
        largest_chars = max(c.metadata.character_count for c in all_chunks) if all_chunks else 0

        smallest_tokens = min(c.estimated_tokens for c in all_chunks) if all_chunks else 0
        largest_tokens = max(c.estimated_tokens for c in all_chunks) if all_chunks else 0

        # Token distribution ranges
        distribution = {
            "< 200 tokens": 0,
            "200 - 400 tokens": 0,
            "400 - 600 tokens": 0,
            "600 - 800 tokens": 0,
            "800 - 1000 tokens": 0,
            "> 1000 tokens": 0,
        }

        for c in all_chunks:
            tokens = c.estimated_tokens
            if tokens < 200:
                distribution["< 200 tokens"] += 1
            elif tokens < 400:
                distribution["200 - 400 tokens"] += 1
            elif tokens < 600:
                distribution["400 - 600 tokens"] += 1
            elif tokens < 800:
                distribution["600 - 800 tokens"] += 1
            elif tokens < 1000:
                distribution["800 - 1000 tokens"] += 1
            else:
                distribution["> 1000 tokens"] += 1

        # Configuration dictionary mapping
        active_config = {
            "rule_set": config.RULE_SET_VERSION,
            "min_chunk_words": config.MIN_CHUNK_WORDS,
            "target_chunk_words": config.TARGET_CHUNK_WORDS,
            "max_chunk_words": config.MAX_CHUNK_WORDS,
            "high_priority_score": config.HIGH_PRIORITY_SCORE,
            "medium_priority_score": config.MEDIUM_PRIORITY_SCORE,
            "token_estimation_ratio": config.TOKEN_ESTIMATION_RATIO,
        }

        # Build Global Metadata
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        chunking_metadata = ChunkingMetadata(
            chunking_version="1.0.0",
            chunked_at=now_iso,
            total_chapters=len(chapters),
            total_chunks=total_chunks,
            average_chunk_words=avg_words,
            average_chunk_characters=avg_chars,
            average_chunk_tokens=avg_tokens,
            hash_algorithm="sha256",
            configuration=active_config,
            validation=validation_result,
        )

        # Update processing history list
        processing_history = original_data.get("processing_history", [])
        processing_history.append({
            "stage": "knowledge_chunking",
            "timestamp": now_iso,
            "version": "0.1.0",
            "input_file": input_path.name,
        })

        book_meta = BookMetadata(
            title=original_data["book"]["title"],
            author=original_data["book"]["author"],
            language=original_data["book"]["language"],
            file_name=original_data["book"]["file_name"],
        )

        result = ChunkingResult(
            schema_version="1.0.0",
            book=book_meta,
            chunking_metadata=chunking_metadata,
            processing_history=processing_history,
            chunks=all_chunks,
        )

        # Ensure output folder exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info("Saving chunks to: %s", output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        # Print statistics summary
        print("\n" + "=" * 50)
        print("          SEMANTIC CHUNKING ENGINE REPORT          ")
        print("=" * 50)
        print(f"Total Chapters Processed:  {len(chapters)}")
        print(f"Total Chunks Generated:    {total_chunks:,}")
        print("-" * 50)
        print("AVERAGES:")
        print(f"  Average Words/Chunk:     {avg_words}")
        print(f"  Average Characters/Chunk: {avg_chars:,}")
        print(f"  Average Tokens/Chunk:     {avg_tokens}")
        print("-" * 50)
        print("EXTREMES (MIN / MAX):")
        print(f"  Words Range:             {smallest_words} / {largest_words}")
        print(f"  Characters Range:        {smallest_chars:,} / {largest_chars:,}")
        print(f"  Estimated Tokens Range:  {smallest_tokens} / {largest_tokens}")
        print("-" * 50)
        print("ESTIMATED TOKEN DISTRIBUTION:")
        for k, v in distribution.items():
            percentage = (v / total_chunks * 100) if total_chunks > 0 else 0
            print(f"  {k:<17} : {v:>5,} ({percentage:>5.2f}%)")
        print("-" * 50)
        print("VALIDATION SUMMARY:")
        print(f"  Validation Status:       {'PASS' if validation_result.is_valid else 'FAIL'}")
        print(f"  Empty Chunks:            {validation_result.empty_chunks}")
        print(f"  Duplicated Content:      {validation_result.duplicated_content_chunks}")
        print(f"  Missing Paragraphs:      {validation_result.missing_paragraphs}")
        print(f"  Orphan Chunks:           {validation_result.orphan_chunks}")
        print(f"  Broken Navigation Links: {validation_result.broken_navigation_links}")
        print("=" * 50 + "\n")

        if not validation_result.is_valid:
            logger.error("Quality checks failed! Please review log files.")
            sys.exit(1)

    except json.JSONDecodeError as err:
        logger.error("Failed to parse JSON content: %s", err)
        sys.exit(1)
    except Exception as err:
        logger.error("Unexpected error during chunking execution: %s", err, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

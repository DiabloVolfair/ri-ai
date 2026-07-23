"""Semantic chunking implementation using rule-based boundaries and size constraints."""

import hashlib
import re
from typing import Any, Dict, List, Tuple

from backend.chunking.config import (
    CONFIDENCE_CHAPTER_END,
    CONFIDENCE_MAX_CHUNK_LIMIT,
    CONFIDENCE_SCENE_BREAK,
    CONFIDENCE_TIME_SKIP,
    CONFIDENCE_LOCATION_CHANGE,
    CONFIDENCE_DIALOGUE_TRANSITION,
    CONFIDENCE_MONOLOGUE_TRANSITION,
    HIGH_PRIORITY_SCORE,
    MAX_CHUNK_WORDS,
    MEDIUM_PRIORITY_SCORE,
    MIN_CHUNK_WORDS,
    SCORE_DIALOGUE_TRANSITION,
    SCORE_LOCATION_CHANGE,
    SCORE_MONOLOGUE_TRANSITION,
    SCORE_SCENE_BREAK,
    SCORE_TIME_SKIP,
    TARGET_CHUNK_WORDS,
    TOKEN_ESTIMATION_RATIO,
)
from backend.chunking.models import Chunk, ChunkMetadata
from backend.chunking.rules import (
    BATTLE_KEYWORDS,
    DIALOGUE_PATTERNS,
    LOCATION_PATTERNS,
    MONOLOGUE_PATTERNS,
    SCENE_BREAK_PATTERNS,
    TIME_PATTERNS,
)


def estimate_tokens(content: str) -> int:
    """Estimate token count for a text string using a deterministic rule-based heuristic.

    Args:
        content: The text content to analyze.

    Returns:
        int: The estimated token count.
    """
    word_count = len(content.split())
    estimated = int(word_count * TOKEN_ESTIMATION_RATIO)
    # Check for Chinese or other non-ASCII characters that map to single tokens
    non_ascii_count = sum(1 for char in content if ord(char) > 127)
    return max(1, estimated + non_ascii_count)


def generate_content_hash(content: str) -> str:
    """Generate a stable content hash for the chunk using SHA-256.

    Args:
        content: The text content to hash.

    Returns:
        str: Hex digest hash prepended with 'sha256:'.
    """
    sha256_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"sha256:{sha256_hash}"


def classify_chunk_type(content: str) -> str:
    """Classify the semantic type of a chunk based on rule-based heuristics.

    Args:
        content: The text content of the chunk.

    Returns:
        str: The classified type (battle, dialogue, monologue, scene, description, mixed).
    """
    paras = content.split("\n\n")
    if not paras:
        return "mixed"

    dialogue_paras = sum(1 for p in paras if DIALOGUE_PATTERNS.search(p))
    monologue_paras = sum(1 for p in paras if MONOLOGUE_PATTERNS.search(p))
    has_scene_break = any(SCENE_BREAK_PATTERNS.search(p) for p in paras)

    content_lower = content.lower()
    battle_keyword_count = 0
    for keyword in BATTLE_KEYWORDS:
        pattern = r"\b" + re.escape(keyword) + r"\b"
        battle_keyword_count += len(re.findall(pattern, content_lower))

    # 1. Battle (keyword frequency count threshold)
    if battle_keyword_count >= 3:
        return "battle"

    # 2. Dialogue (majority of paragraphs contain dialogue quotes)
    if dialogue_paras > len(paras) / 2:
        return "dialogue"

    # 3. Monologue (majority of paragraphs match monologue markers)
    if monologue_paras > len(paras) / 2:
        return "monologue"

    # 4. Scene Break presence
    if has_scene_break:
        return "scene"

    # 5. Descriptive text (no dialogue or monologue)
    if dialogue_paras == 0 and monologue_paras == 0:
        return "description"

    return "mixed"


def compute_boundary(p_curr: str, p_next: str) -> Tuple[int, str, float]:
    """Score the boundary transition between consecutive paragraphs.

    Args:
        p_curr: The current paragraph.
        p_next: The next paragraph.

    Returns:
        Tuple[int, str, float]: Accumulated score, primary reason, and confidence.
    """
    score = 0
    best_reason = "max_chunk_limit"
    best_confidence = CONFIDENCE_MAX_CHUNK_LIMIT
    highest_rule_score = -1

    # 1. Scene break
    if SCENE_BREAK_PATTERNS.search(p_curr):
        score += SCORE_SCENE_BREAK
        if SCORE_SCENE_BREAK > highest_rule_score:
            highest_rule_score = SCORE_SCENE_BREAK
            best_reason = "scene_break"
            best_confidence = CONFIDENCE_SCENE_BREAK

    # 2. Time skip
    if TIME_PATTERNS.search(p_next):
        score += SCORE_TIME_SKIP
        if SCORE_TIME_SKIP > highest_rule_score:
            highest_rule_score = SCORE_TIME_SKIP
            best_reason = "time_skip"
            best_confidence = CONFIDENCE_TIME_SKIP

    # 3. Location change
    if LOCATION_PATTERNS.search(p_next):
        score += SCORE_LOCATION_CHANGE
        if SCORE_LOCATION_CHANGE > highest_rule_score:
            highest_rule_score = SCORE_LOCATION_CHANGE
            best_reason = "location_change"
            best_confidence = CONFIDENCE_LOCATION_CHANGE

    # 4. Dialogue transition
    has_dialogue_curr = bool(DIALOGUE_PATTERNS.search(p_curr))
    has_dialogue_next = bool(DIALOGUE_PATTERNS.search(p_next))
    if has_dialogue_curr != has_dialogue_next:
        score += SCORE_DIALOGUE_TRANSITION
        if SCORE_DIALOGUE_TRANSITION > highest_rule_score:
            highest_rule_score = SCORE_DIALOGUE_TRANSITION
            best_reason = "dialogue_transition"
            best_confidence = CONFIDENCE_DIALOGUE_TRANSITION

    # 5. Monologue transition
    if MONOLOGUE_PATTERNS.search(p_next):
        score += SCORE_MONOLOGUE_TRANSITION
        if SCORE_MONOLOGUE_TRANSITION > highest_rule_score:
            highest_rule_score = SCORE_MONOLOGUE_TRANSITION
            best_reason = "monologue_transition"
            best_confidence = CONFIDENCE_MONOLOGUE_TRANSITION

    return score, best_reason, best_confidence


class RuleBasedSemanticChunker:
    """Chunks cleaned book chapters into semantically meaningful chunks."""

    def chunk_chapter(
        self,
        chapter_number: int,
        title: str,
        clean_content: str,
        source_file: str,
    ) -> List[Chunk]:
        """Segment clean chapter content into semantically coherent Chunk objects.

        Args:
            chapter_number: Chapter sequence number.
            title: Title of the chapter.
            clean_content: Preprocessed chapter content.
            source_file: Source book filename.

        Returns:
            List[Chunk]: Segmented Chunk instances. Note that IDs and navigation links
                will be post-processed globally to ensure uniqueness and completeness.
        """
        paragraphs = clean_content.split("\n\n")
        if not paragraphs or not paragraphs[0].strip():
            return []

        # Precompute gap scores between paragraphs
        gap_details = []
        for i in range(len(paragraphs) - 1):
            score, reason, confidence = compute_boundary(paragraphs[i], paragraphs[i+1])
            gap_details.append({
                "score": score,
                "reason": reason,
                "confidence": confidence
            })

        chunks_data = []
        buffer_paras = []
        buffer_words = 0
        start_index = 0

        i = 0
        while i < len(paragraphs):
            p = paragraphs[i]
            buffer_paras.append(p)
            buffer_words += len(p.split())

            # Chapter end handling
            if i == len(paragraphs) - 1:
                chunks_data.append((buffer_paras, start_index, i, "chapter_end", CONFIDENCE_CHAPTER_END))
                break

            # Process chunk boundaries if minimum size threshold is met
            if buffer_words >= MIN_CHUNK_WORDS:
                gap = gap_details[i]

                # Case A: High-priority split (scene break or time skip)
                if gap["score"] >= HIGH_PRIORITY_SCORE:
                    chunks_data.append((buffer_paras, start_index, i, gap["reason"], gap["confidence"]))
                    buffer_paras = []
                    buffer_words = 0
                    start_index = i + 1
                    i += 1
                    continue

                # Case B: Target size reached and medium-priority split encountered
                if buffer_words >= TARGET_CHUNK_WORDS and gap["score"] >= MEDIUM_PRIORITY_SCORE:
                    chunks_data.append((buffer_paras, start_index, i, gap["reason"], gap["confidence"]))
                    buffer_paras = []
                    buffer_words = 0
                    start_index = i + 1
                    i += 1
                    continue

                # Case C: Maximum word limit reached (requires optimal backtracking split)
                if buffer_words >= MAX_CHUNK_WORDS:
                    best_g = start_index
                    best_score = -1

                    for g in range(start_index, i):
                        g_score = gap_details[g]["score"]
                        if g_score >= best_score:
                            best_score = g_score
                            best_g = g

                    chunk_paras = paragraphs[start_index : best_g + 1]
                    best_gap = gap_details[best_g]
                    split_reason = best_gap["reason"] if best_score > 0 else "max_chunk_limit"
                    split_conf = best_gap["confidence"] if best_score > 0 else CONFIDENCE_MAX_CHUNK_LIMIT

                    chunks_data.append((chunk_paras, start_index, best_g, split_reason, split_conf))

                    # Reinitialize buffer for backtrack processing starting from best_g + 1
                    buffer_paras = []
                    buffer_words = 0
                    start_index = best_g + 1
                    
                    # Backtrack loop counter and rebuild buffer
                    i = start_index
                    continue

            i += 1

        # Instantiate Chunk objects from chunk data
        results = []
        for idx, (paras, start_idx, end_idx, reason, confidence) in enumerate(chunks_data):
            chunk_content = "\n\n".join(paras)
            chunk_index = idx + 1
            chunk_id = f"RI-{chapter_number:04d}-{chunk_index:03d}"
            content_hash = generate_content_hash(chunk_content)
            chunk_type = classify_chunk_type(chunk_content)
            est_tokens = estimate_tokens(chunk_content)

            meta = ChunkMetadata(
                source_file=source_file,
                chapter_title=title,
                paragraph_count=len(paras),
                character_count=len(chunk_content),
                word_count=len(chunk_content.split()),
                start_paragraph=start_idx,
                end_paragraph=end_idx,
                book_id="reverend_insanity",
            )

            results.append(
                Chunk(
                    chunk_id=chunk_id,
                    chapter_number=chapter_number,
                    chunk_index=chunk_index,
                    content=chunk_content,
                    content_hash=content_hash,
                    chunk_type=chunk_type,
                    estimated_tokens=est_tokens,
                    boundary_reason=reason,
                    confidence_score=confidence,
                    previous_chunk=None,  # Populated globally post-run
                    next_chunk=None,      # Populated globally post-run
                    metadata=meta,
                )
            )

        return results

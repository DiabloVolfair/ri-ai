"""Validation logic for generated text embeddings."""

import math
from typing import List, Tuple

from backend.embeddings.models import EmbeddingRecord


def validate_embeddings(
    embeddings: List[EmbeddingRecord],
    chunk_ids: List[str],
    expected_dimension: int,
    check_normalized: bool = True,
    tolerance: float = 1e-4,
) -> Tuple[bool, List[str]]:
    """Validates the generated embeddings list against quality constraints.

    Args:
        embeddings: List of generated EmbeddingRecord structures.
        chunk_ids: List of source chunk IDs.
        expected_dimension: Configured embedding vector dimension.
        check_normalized: If True, validates vector magnitude is close to 1.0.
        tolerance: Numeric margin of error allowed during normalization checks.

    Returns:
        Tuple[bool, List[str]]: Validation success status and list of validation errors.
    """
    errors = []

    # 1. No missing embeddings (count check)
    if len(embeddings) != len(chunk_ids):
        errors.append(
            f"Embedding record count ({len(embeddings)}) does not match "
            f"source chunk count ({len(chunk_ids)})."
        )

    # 2. Key mapping and duplicate checks
    seen_ids = set()
    embedding_map = {}
    for record in embeddings:
        cid = record.chunk_id
        if cid in seen_ids:
            errors.append(f"Duplicate chunk_id found in embeddings list: {cid}")
        seen_ids.add(cid)
        embedding_map[cid] = record

    # 3. Missing chunk IDs check
    missing_ids = [cid for cid in chunk_ids if cid not in seen_ids]
    if missing_ids:
        errors.append(
            f"Missing embeddings for chunk IDs: {missing_ids[:10]} "
            f"(Total missing: {len(missing_ids)})"
        )

    # 4. Check each individual embedding vector properties
    for record in embeddings:
        vec = record.embedding
        cid = record.chunk_id

        # Verify dimension
        if len(vec) != expected_dimension:
            errors.append(
                f"Embedding vector dimension for {cid} is {len(vec)}, "
                f"expected {expected_dimension}."
            )

        # Verify no NaN or Infinity values
        has_nan = False
        has_inf = False
        for val in vec:
            if math.isnan(val):
                has_nan = True
            if math.isinf(val):
                has_inf = True

        if has_nan:
            errors.append(f"Embedding vector for {cid} contains NaN value(s).")
        if has_inf:
            errors.append(f"Embedding vector for {cid} contains Infinity value(s).")

        # Verify normalization
        if check_normalized:
            sum_of_squares = sum(val * val for val in vec)
            magnitude = math.sqrt(sum_of_squares)
            if abs(magnitude - 1.0) > tolerance:
                errors.append(
                    f"Embedding vector for {cid} is not L2-normalized. "
                    f"Magnitude: {magnitude:.6f} (tolerance: {tolerance})."
                )

    is_valid = len(errors) == 0
    return is_valid, errors

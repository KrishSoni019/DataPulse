"""Exact and near-duplicate detection utilities."""

import math

import pandas as pd
from rapidfuzz import fuzz

from datapulse.validation import is_missing


def find_exact_duplicates(
    dataframe: pd.DataFrame,
    subset: list[str] | None = None
) -> dict:
    """
    Identify exact duplicate rows.

    Keeps the first occurrence and returns duplicate records separately.
    The original DataFrame is never modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if subset is None:
        subset = list(dataframe.columns)

    if not isinstance(subset, list) or not subset:
        raise ValueError("subset must be a non-empty list.")

    missing_columns = [
        column for column in subset
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found: {missing_columns}"
        )

    try:
        duplicate_mask = dataframe.duplicated(
            subset=subset,
            keep="first"
        )
    except TypeError as exc:
        raise ValueError(
            "Duplicate detection requires scalar column values."
        ) from exc

    unique_records = dataframe.loc[
        ~duplicate_mask
    ].copy()

    duplicate_records = dataframe.loc[
        duplicate_mask
    ].copy()

    return {
        "row_count": len(dataframe),
        "unique_row_count": len(unique_records),
        "duplicate_count": int(duplicate_mask.sum()),
        "subset": subset,
        "duplicate_mask": duplicate_mask.tolist(),
        "unique_records": unique_records,
        "duplicate_records": duplicate_records,
    }


def detect_near_duplicates(
    dataframe: pd.DataFrame,
    column: str,
    threshold: float = 85.0,
    max_comparisons: int = 100_000
) -> dict:
    """
    Identify similar text values using RapidFuzz.

    Near duplicates are flagged for review, never automatically removed.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if column not in dataframe.columns:
        raise KeyError(f"Column '{column}' does not exist.")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 100
    ):
        raise ValueError("threshold must be between 0 and 100.")

    if (
        isinstance(max_comparisons, bool)
        or not isinstance(max_comparisons, int)
        or max_comparisons < 1
    ):
        raise ValueError("max_comparisons must be a positive integer.")

    candidates = []

    for position, value in enumerate(dataframe[column]):
        if is_missing(value) or not isinstance(value, str):
            continue

        normalized = value.strip().casefold()

        if not normalized:
            continue

        candidates.append({
            "position": position,
            "row_index": str(dataframe.index[position]),
            "value": value,
            "normalized": normalized,
        })

    candidate_count = len(candidates)
    comparisons = candidate_count * (candidate_count - 1) // 2

    if comparisons > max_comparisons:
        raise ValueError(
            f"Required comparisons ({comparisons}) exceed "
            f"the configured limit ({max_comparisons})."
        )

    matches = []

    for i in range(candidate_count):
        first = candidates[i]

        for j in range(i + 1, candidate_count):
            second = candidates[j]

            # Exact matches belong to exact deduplication.
            if first["normalized"] == second["normalized"]:
                continue

            score = fuzz.ratio(
                first["normalized"],
                second["normalized"]
            )

            if score >= threshold:
                matches.append({
                    "first_position": first["position"],
                    "second_position": second["position"],
                    "first_row_index": first["row_index"],
                    "second_row_index": second["row_index"],
                    "first_value": first["value"],
                    "second_value": second["value"],
                    "similarity": round(score, 2),
                })

    return {
        "column": column,
        "threshold": threshold,
        "candidate_count": candidate_count,
        "comparisons": comparisons,
        "near_duplicate_count": len(matches),
        "matches": matches,
    }
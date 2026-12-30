"""Integrated DataPulse data quality processing pipeline."""

import pandas as pd

from datapulse.profiler import generate_profile_report
from datapulse.validation import validate_dataset
from datapulse.cleaning import clean_dataset
from datapulse.deduplication import (
    find_exact_duplicates,
    detect_near_duplicates,
)
from datapulse.outliers import detect_outliers_iqr


RESERVED_COLUMNS = {
    "_datapulse_source_position",
    "_datapulse_rejection_reason",
    "_datapulse_validation_errors",
}


def run_quality_pipeline(
    dataframe: pd.DataFrame,
    rules: dict,
    cleaning_options: dict | None = None,
    deduplicate_subset: list[str] | None = None,
    near_duplicate_columns: list[str] | None = None,
    near_duplicate_threshold: float = 90.0,
    outlier_multiplier: float = 1.5,
) -> dict:
    """
    Run the complete DataPulse quality workflow.

    Workflow:
        1. Profile the original dataset.
        2. Validate records.
        3. Clean valid records.
        4. Reject rows removed by selected cleaning strategies.
        5. Remove exact duplicate records.
        6. Flag near duplicates and outliers.

    Returns:
        cleaned_records
        rejected_records
        report

    The original DataFrame is never modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    conflicts = RESERVED_COLUMNS.intersection(dataframe.columns)

    if conflicts:
        raise ValueError(
            f"Dataset uses reserved DataPulse columns: {sorted(conflicts)}"
        )

    if near_duplicate_columns is not None and not isinstance(
        near_duplicate_columns, list
    ):
        raise ValueError("near_duplicate_columns must be a list.")

    # Use positional indexes to track source records reliably.
    source = dataframe.copy(deep=True)
    source.index = pd.RangeIndex(len(source))

    # 1. Profile the original dataset.
    profile_report = generate_profile_report(source)

    # 2. Validate the dataset.
    validation = validate_dataset(source, rules)

    valid_positions = [
        position
        for position, valid in enumerate(validation["valid_mask"])
        if valid
    ]

    invalid_positions = [
        position
        for position, valid in enumerate(validation["valid_mask"])
        if not valid
    ]

    valid_records = source.iloc[valid_positions].copy()
    invalid_records = source.iloc[invalid_positions].copy()

    error_lookup = {
        item["row_position"]: item["errors"]
        for item in validation["row_errors"]
    }

    # Preserve rejected records and their validation explanations.
    if len(invalid_records):
        invalid_records["_datapulse_rejection_reason"] = (
            "validation_failed"
        )

        invalid_records["_datapulse_validation_errors"] = [
            error_lookup.get(position, [])
            + [
                {
                    "rule": "schema",
                    "message": message,
                }
                for message in validation["schema_errors"]
            ]
            for position in invalid_positions
        ]

    # 3. Clean only validation-approved records.
    cleaned, cleaning_report = clean_dataset(
        valid_records,
        cleaning_options,
    )

    # 4. Preserve records removed by cleaning strategies.
    dropped_records = valid_records.loc[
        ~valid_records.index.isin(cleaned.index)
    ].copy()

    if len(dropped_records):
        dropped_records["_datapulse_rejection_reason"] = (
            "dropped_by_cleaning"
        )

        dropped_records["_datapulse_validation_errors"] = [
            [] for _ in range(len(dropped_records))
        ]

    # 5. Remove exact duplicates from cleaned records.
    if len(cleaned.columns) > 0:
        exact_result = find_exact_duplicates(
            cleaned,
            subset=deduplicate_subset,
        )

        cleaned_records = exact_result["unique_records"]
        duplicate_records = exact_result["duplicate_records"]

        exact_duplicate_count = exact_result["duplicate_count"]
        duplicate_subset = exact_result["subset"]

    else:
        cleaned_records = cleaned.copy()
        duplicate_records = cleaned.iloc[0:0].copy()

        exact_duplicate_count = 0
        duplicate_subset = []

    if len(duplicate_records):
        duplicate_records["_datapulse_rejection_reason"] = (
            "exact_duplicate"
        )

        duplicate_records["_datapulse_validation_errors"] = [
            [] for _ in range(len(duplicate_records))
        ]

    # 6. Combine all rejected records.
    rejected_parts = [
        part
        for part in (
            invalid_records,
            dropped_records,
            duplicate_records,
        )
        if len(part) > 0
    ]

    if rejected_parts:
        rejected_records = pd.concat(
            rejected_parts,
            axis=0,
        )
    else:
        rejected_records = source.iloc[0:0].copy()

        rejected_records["_datapulse_rejection_reason"] = pd.Series(
            dtype="object"
        )

        rejected_records["_datapulse_validation_errors"] = pd.Series(
            dtype="object"
        )

    # Add original zero-based source positions.
    cleaned_records.insert(
        0,
        "_datapulse_source_position",
        cleaned_records.index,
    )

    rejected_records.insert(
        0,
        "_datapulse_source_position",
        rejected_records.index,
    )

    # 7. Identify near duplicates for review.
    near_duplicate_reports = {}

    for column in near_duplicate_columns or []:
        near_duplicate_reports[column] = detect_near_duplicates(
            cleaned_records,
            column=column,
            threshold=near_duplicate_threshold,
        )

    total_near_duplicates = sum(
        result["near_duplicate_count"]
        for result in near_duplicate_reports.values()
    )

    # 8. Identify potential numerical outliers.
    outlier_report = detect_outliers_iqr(
        cleaned_records,
        multiplier=outlier_multiplier,
    )

    # 9. Build the consolidated processing report.
    report = {
        "input_rows": len(source),

        "validation": {
            "valid_rows": validation["valid_row_count"],
            "invalid_rows": validation["invalid_row_count"],
            "schema_errors": validation["schema_errors"],
            "row_errors": validation["row_errors"],
        },

        "cleaning": cleaning_report,

        "deduplication": {
            "duplicate_count": exact_duplicate_count,
            "unique_row_count": len(cleaned_records),
            "subset": duplicate_subset,
        },

        "near_duplicates": {
            "total_matches": total_near_duplicates,
            "columns": near_duplicate_reports,
        },

        "outliers": outlier_report,

        "final_clean_rows": len(cleaned_records),
        "final_rejected_rows": len(rejected_records),
    }

    return {
        "cleaned_records": cleaned_records,
        "rejected_records": rejected_records,
        "report": report,
    }
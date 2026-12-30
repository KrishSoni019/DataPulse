import pandas as pd
import pytest

from datapulse.quality_engine import run_quality_pipeline


def sample_rules():
    return {
        "required_columns": ["order_id", "email"],
        "columns": {
            "order_id": {
                "type": "integer",
                "nullable": False,
                "min": 1,
            },
            "name": {
                "type": "string",
                "nullable": False,
            },
            "email": {
                "type": "email",
                "nullable": False,
            },
            "amount": {
                "type": "numeric",
                "min": 0,
            },
        },
    }


def test_runs_complete_quality_pipeline():
    df = pd.DataFrame({
        "order_id": [1, 2, 1, 3],
        "name": [" Rahul ", "Priya", "Rahul", "Bad"],
        "email": [
            "rahul@example.com",
            "priya@example.com",
            "rahul@example.com",
            "invalid-email",
        ],
        "amount": [100, 200, 100, -5],
    })

    result = run_quality_pipeline(
        df,
        rules=sample_rules(),
        cleaning_options={"trim_whitespace": True},
    )

    assert len(result["cleaned_records"]) == 2
    assert len(result["rejected_records"]) == 2

    assert result["report"]["input_rows"] == 4
    assert result["report"]["validation"]["valid_rows"] == 3
    assert result["report"]["validation"]["invalid_rows"] == 1

    assert result["report"]["deduplication"]["duplicate_count"] == 1


def test_preserves_validation_errors_in_rejected_records():
    df = pd.DataFrame({
        "order_id": [1, 2],
        "name": ["Rahul", "Priya"],
        "email": ["rahul@example.com", "wrong-email"],
        "amount": [100, 200],
    })

    result = run_quality_pipeline(df, sample_rules())

    rejected = result["rejected_records"]

    assert len(rejected) == 1
    assert rejected.iloc[0]["_datapulse_rejection_reason"] == (
        "validation_failed"
    )

    assert rejected.iloc[0]["_datapulse_validation_errors"]


def test_preserves_rows_dropped_by_cleaning():
    df = pd.DataFrame({
        "order_id": [1, 2, 3],
        "name": ["Rahul", "Priya", "Amit"],
        "email": [
            "rahul@example.com",
            "priya@example.com",
            "amit@example.com",
        ],
        "amount": [100, None, 300],
    })

    result = run_quality_pipeline(
        df,
        rules=sample_rules(),
        cleaning_options={
            "missing_values": {
                "amount": "drop_rows"
            }
        },
    )

    assert len(result["cleaned_records"]) == 2
    assert len(result["rejected_records"]) == 1

    assert result["rejected_records"].iloc[0][
        "_datapulse_rejection_reason"
    ] == "dropped_by_cleaning"


def test_reports_near_duplicates_and_outliers():
    df = pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5],
        "name": ["Alpha", "Alphaa", "Beta", "Gamma", "Delta"],
        "email": [
            "a@example.com",
            "b@example.com",
            "c@example.com",
            "d@example.com",
            "e@example.com",
        ],
        "amount": [10, 11, 12, 13, 100],
    })

    result = run_quality_pipeline(
        df,
        rules=sample_rules(),
        near_duplicate_columns=["name"],
        near_duplicate_threshold=85,
    )

    assert result["report"]["near_duplicates"]["total_matches"] == 1
    assert result["report"]["outliers"]["total_outliers"] == 1

    # Near duplicates and outliers are flagged, not rejected.
    assert len(result["cleaned_records"]) == 5


def test_original_dataframe_is_not_modified():
    df = pd.DataFrame({
        "order_id": [1, 2],
        "name": [" Rahul ", "Priya"],
        "email": ["rahul@example.com", "priya@example.com"],
        "amount": [100, 200],
    })

    original = df.copy(deep=True)

    run_quality_pipeline(df, sample_rules())

    pd.testing.assert_frame_equal(df, original)


def test_rejects_invalid_input():
    with pytest.raises(TypeError):
        run_quality_pipeline(
            [1, 2, 3],
            rules={},
        )


def test_handles_missing_required_column():
    df = pd.DataFrame({
        "name": ["Rahul", "Priya"],
    })

    result = run_quality_pipeline(
        df,
        rules={"required_columns": ["email"]},
    )

    assert len(result["cleaned_records"]) == 0
    assert len(result["rejected_records"]) == 2
    assert result["report"]["validation"]["schema_errors"]
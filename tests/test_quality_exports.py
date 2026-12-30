import json

import pandas as pd
import pytest

from datapulse.exporters import export_quality_results


def sample_quality_result():
    cleaned = pd.DataFrame({
        "_datapulse_source_position": [0, 2],
        "customer": ["Rahul", "Amit"],
        "amount": [1500, 2500],
    })

    rejected = pd.DataFrame({
        "_datapulse_source_position": [1],
        "customer": ["Priya"],
        "amount": [-100],
        "_datapulse_rejection_reason": ["validation_failed"],
        "_datapulse_validation_errors": [
            [{
                "column": "amount",
                "rule": "min",
                "message": "Value must be at least 0.",
            }]
        ],
    })

    report = {
        "input_rows": 3,
        "final_clean_rows": 2,
        "final_rejected_rows": 1,
        "generated_at": pd.Timestamp("2026-12-31"),
    }

    return {
        "cleaned_records": cleaned,
        "rejected_records": rejected,
        "report": report,
    }


def test_exports_cleaned_rejected_and_quality_report(tmp_path):
    result = sample_quality_result()
    output = tmp_path / "run_001"

    metadata = export_quality_results(result, output)

    assert (output / "cleaned.csv").exists()
    assert (output / "cleaned.parquet").exists()
    assert (output / "rejected.csv").exists()
    assert (output / "rejected.parquet").exists()
    assert (output / "reports/quality_report.json").exists()

    assert len(metadata["files"]) == 5

    loaded_cleaned = pd.read_parquet(
        output / "cleaned.parquet"
    )

    loaded_rejected = pd.read_parquet(
        output / "rejected.parquet"
    )

    assert len(loaded_cleaned) == 2
    assert len(loaded_rejected) == 1

    assert (
        loaded_rejected.iloc[0]["_datapulse_rejection_reason"]
        == "validation_failed"
    )


def test_exports_csv_only(tmp_path):
    result = sample_quality_result()
    output = tmp_path / "csv_run"

    export_quality_results(
        result,
        output,
        formats=("csv",),
    )

    assert (output / "cleaned.csv").exists()
    assert (output / "rejected.csv").exists()

    assert not (output / "cleaned.parquet").exists()
    assert not (output / "rejected.parquet").exists()

    assert (output / "reports/quality_report.json").exists()


def test_quality_report_is_valid_json(tmp_path):
    result = sample_quality_result()
    output = tmp_path / "run_002"

    export_quality_results(result, output)

    report_path = output / "reports/quality_report.json"

    with report_path.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["input_rows"] == 3
    assert report["final_clean_rows"] == 2
    assert report["generated_at"] == "2026-12-31T00:00:00"


def test_preserves_rejection_metadata_in_csv(tmp_path):
    result = sample_quality_result()
    output = tmp_path / "run_003"

    export_quality_results(
        result,
        output,
        formats=("csv",),
    )

    rejected = pd.read_csv(output / "rejected.csv")

    assert "_datapulse_rejection_reason" in rejected.columns
    assert "_datapulse_validation_errors" in rejected.columns

    assert rejected.iloc[0][
        "_datapulse_rejection_reason"
    ] == "validation_failed"


def test_rejects_existing_output_directory(tmp_path):
    result = sample_quality_result()
    output = tmp_path / "existing_run"

    output.mkdir()

    with pytest.raises(FileExistsError):
        export_quality_results(result, output)


def test_rejects_invalid_quality_result(tmp_path):
    with pytest.raises(ValueError):
        export_quality_results(
            {"cleaned_records": pd.DataFrame()},
            tmp_path / "invalid_run",
        )


def test_rejects_unsupported_export_format(tmp_path):
    result = sample_quality_result()

    with pytest.raises(ValueError):
        export_quality_results(
            result,
            tmp_path / "invalid_format",
            formats=("xlsx",),
        )
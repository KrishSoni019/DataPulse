import json

import numpy as np
import pandas as pd
import pytest

from datapulse.history import (
    initialize_history_db,
    start_run,
    complete_run,
    fail_run,
    get_run,
    list_runs,
)


def test_initializes_history_database(tmp_path):
    database = tmp_path / "storage" / "datapulse.db"

    result = initialize_history_db(database)

    assert database.exists()
    assert result.endswith("datapulse.db")


def test_starts_pipeline_run(tmp_path):
    database = tmp_path / "history.db"

    run = start_run(
        database,
        dataset_name="customers.csv",
        source_path="data/raw/customers.csv",
        input_rows=1000,
        run_id="run_001",
    )

    assert run["run_id"] == "run_001"
    assert run["dataset_name"] == "customers.csv"
    assert run["status"] == "running"
    assert run["input_rows"] == 1000
    assert run["started_at"] is not None
    assert run["completed_at"] is None


def test_completes_run_and_saves_quality_metrics(tmp_path):
    database = tmp_path / "history.db"

    start_run(
        database,
        dataset_name="orders.csv",
        input_rows=100,
        run_id="run_002",
    )

    completed = complete_run(
        database,
        run_id="run_002",
        clean_rows=90,
        rejected_rows=10,
        quality_metrics={
            "quality_score": 92.5,
            "processed_records": np.int64(100),
            "generated_at": pd.Timestamp("2026-12-31"),
        },
        output_dir="data/processed/run_002",
    )

    assert completed["status"] == "success"
    assert completed["clean_rows"] == 90
    assert completed["rejected_rows"] == 10
    assert completed["duration_seconds"] >= 0

    assert completed["quality_metrics"]["quality_score"] == 92.5
    assert completed["quality_metrics"]["processed_records"] == 100
    assert (
        completed["quality_metrics"]["generated_at"]
        == "2026-12-31T00:00:00"
    )

    assert completed["output_dir"] == "data/processed/run_002"


def test_fails_run_and_records_error(tmp_path):
    database = tmp_path / "history.db"

    start_run(
        database,
        dataset_name="orders.csv",
        run_id="run_003",
    )

    failed = fail_run(
        database,
        "run_003",
        "Invalid dataset format.",
    )

    assert failed["status"] == "failed"
    assert failed["error_message"] == "Invalid dataset format."
    assert failed["completed_at"] is not None
    assert failed["duration_seconds"] >= 0


def test_returns_none_for_unknown_run(tmp_path):
    database = tmp_path / "history.db"

    initialize_history_db(database)

    result = get_run(database, "unknown_run")

    assert result is None


def test_lists_runs_with_status_filter(tmp_path):
    database = tmp_path / "history.db"

    start_run(database, "customers.csv", run_id="run_004")
    start_run(database, "orders.csv", run_id="run_005")

    complete_run(
        database,
        "run_004",
        clean_rows=80,
        rejected_rows=20,
    )

    fail_run(
        database,
        "run_005",
        "Processing failed.",
    )

    all_runs = list_runs(database)
    successful_runs = list_runs(database, status="success")
    failed_runs = list_runs(database, status="failed")

    assert len(all_runs) == 2
    assert len(successful_runs) == 1
    assert len(failed_runs) == 1

    assert successful_runs[0]["run_id"] == "run_004"
    assert failed_runs[0]["run_id"] == "run_005"


def test_prevents_completing_run_twice(tmp_path):
    database = tmp_path / "history.db"

    start_run(
        database,
        "customers.csv",
        run_id="run_006",
    )

    complete_run(
        database,
        "run_006",
        clean_rows=10,
        rejected_rows=0,
    )

    with pytest.raises(ValueError):
        complete_run(
            database,
            "run_006",
            clean_rows=9,
            rejected_rows=1,
        )


def test_validates_row_counts_and_list_limit(tmp_path):
    database = tmp_path / "history.db"

    start_run(
        database,
        "customers.csv",
        run_id="run_007",
    )

    with pytest.raises(ValueError):
        complete_run(
            database,
            "run_007",
            clean_rows=-1,
            rejected_rows=0,
        )

    with pytest.raises(ValueError):
        list_runs(database, limit=0)

    with pytest.raises(ValueError):
        list_runs(database, status="unknown")
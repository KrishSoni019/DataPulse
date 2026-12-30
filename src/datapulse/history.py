"""SQLite-based pipeline execution history for DataPulse."""

import json
import math
import sqlite3
import uuid

from contextlib import contextmanager
from datetime import datetime, timezone, date
from numbers import Integral
from pathlib import Path


VALID_STATUSES = {"running", "success", "failed"}


def _prepare_path(database_path):
    """Prepare and validate the SQLite database path."""

    path = Path(database_path).expanduser()

    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Database path is a directory: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    return path


@contextmanager
def _database_connection(database_path):
    """Manage SQLite connections and transactions safely."""

    path = _prepare_path(database_path)

    connection = sqlite3.connect(
        str(path),
        timeout=10,
    )

    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def _to_json_safe(value):
    """Convert common Python, Pandas and NumPy values to JSON values."""

    if value is None:
        return None

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    if isinstance(value, bool):
        return value

    if isinstance(value, Integral):
        return int(value)

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    # Handle NumPy scalar values.
    if hasattr(value, "item"):
        return _to_json_safe(value.item())

    if isinstance(value, str):
        return value

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def _serialize_metrics(metrics):
    """Serialize quality metrics safely."""

    if metrics is None:
        return None

    if not isinstance(metrics, dict):
        raise TypeError("quality_metrics must be a dictionary.")

    return json.dumps(
        _to_json_safe(metrics),
        allow_nan=False,
    )


def _record_to_dict(record):
    """Convert a SQLite row into a Python dictionary."""

    if record is None:
        return None

    result = dict(record)

    if result["quality_metrics"] is not None:
        result["quality_metrics"] = json.loads(
            result["quality_metrics"]
        )

    return result


def _validate_non_negative_integer(name, value):
    """Validate row counts."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < 0
    ):
        raise ValueError(
            f"{name} must be a non-negative integer."
        )

    return int(value)


def initialize_history_db(database_path):
    """Create the pipeline history database and table."""

    path = _prepare_path(database_path)

    with _database_connection(path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id TEXT PRIMARY KEY,
                dataset_name TEXT NOT NULL,
                source_path TEXT,

                status TEXT NOT NULL
                    CHECK(status IN ('running', 'success', 'failed')),

                started_at TEXT NOT NULL,
                completed_at TEXT,
                duration_seconds REAL,

                input_rows INTEGER,
                clean_rows INTEGER,
                rejected_rows INTEGER,

                quality_metrics TEXT,
                output_dir TEXT,
                error_message TEXT
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_pipeline_runs_started_at
            ON pipeline_runs(started_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_pipeline_runs_status
            ON pipeline_runs(status)
        """)

    return str(path.resolve())


def get_run(database_path, run_id):
    """Retrieve one pipeline execution by its run ID."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    initialize_history_db(database_path)

    with _database_connection(database_path) as connection:

        record = connection.execute(
            """
            SELECT *
            FROM pipeline_runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

    return _record_to_dict(record)


def start_run(
    database_path,
    dataset_name,
    source_path=None,
    input_rows=None,
    run_id=None,
):
    """Register a new pipeline execution."""

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty string.")

    if source_path is not None and not isinstance(
        source_path, (str, Path)
    ):
        raise TypeError("source_path must be a string or Path.")

    if input_rows is not None:
        input_rows = _validate_non_negative_integer(
            "input_rows", input_rows
        )

    run_id = run_id or str(uuid.uuid4())

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    started_at = datetime.now(timezone.utc).isoformat()

    initialize_history_db(database_path)

    with _database_connection(database_path) as connection:

        connection.execute(
            """
            INSERT INTO pipeline_runs (
                run_id,
                dataset_name,
                source_path,
                status,
                started_at,
                input_rows
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                dataset_name.strip(),
                str(source_path) if source_path is not None else None,
                "running",
                started_at,
                input_rows,
            ),
        )

    return get_run(database_path, run_id)


def complete_run(
    database_path,
    run_id,
    clean_rows,
    rejected_rows,
    quality_metrics=None,
    output_dir=None,
):
    """Mark a pipeline run as successfully completed."""

    clean_rows = _validate_non_negative_integer(
        "clean_rows", clean_rows
    )

    rejected_rows = _validate_non_negative_integer(
        "rejected_rows", rejected_rows
    )

    if output_dir is not None and not isinstance(
        output_dir, (str, Path)
    ):
        raise TypeError("output_dir must be a string or Path.")

    metrics_json = _serialize_metrics(quality_metrics)

    initialize_history_db(database_path)

    with _database_connection(database_path) as connection:

        record = connection.execute(
            """
            SELECT started_at, status
            FROM pipeline_runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

        if record is None:
            raise KeyError(f"Run not found: {run_id}")

        if record["status"] != "running":
            raise ValueError(
                f"Cannot complete a run with status "
                f"'{record['status']}'."
            )

        completed_at = datetime.now(timezone.utc)
        started_at = datetime.fromisoformat(record["started_at"])

        duration = max(
            0.0,
            (completed_at - started_at).total_seconds(),
        )

        cursor = connection.execute(
            """
            UPDATE pipeline_runs
            SET
                status = 'success',
                completed_at = ?,
                duration_seconds = ?,
                clean_rows = ?,
                rejected_rows = ?,
                quality_metrics = ?,
                output_dir = ?
            WHERE run_id = ? AND status = 'running'
            """,
            (
                completed_at.isoformat(),
                duration,
                clean_rows,
                rejected_rows,
                metrics_json,
                str(output_dir) if output_dir is not None else None,
                run_id,
            ),
        )

        if cursor.rowcount != 1:
            raise ValueError("Pipeline run could not be completed.")

    return get_run(database_path, run_id)


def fail_run(database_path, run_id, error_message):
    """Mark a pipeline execution as failed."""

    if not isinstance(error_message, str) or not error_message.strip():
        raise ValueError("error_message must be a non-empty string.")

    initialize_history_db(database_path)

    with _database_connection(database_path) as connection:

        record = connection.execute(
            """
            SELECT started_at, status
            FROM pipeline_runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

        if record is None:
            raise KeyError(f"Run not found: {run_id}")

        if record["status"] != "running":
            raise ValueError(
                f"Cannot fail a run with status '{record['status']}'."
            )

        completed_at = datetime.now(timezone.utc)
        started_at = datetime.fromisoformat(record["started_at"])

        duration = max(
            0.0,
            (completed_at - started_at).total_seconds(),
        )

        connection.execute(
            """
            UPDATE pipeline_runs
            SET
                status = 'failed',
                completed_at = ?,
                duration_seconds = ?,
                error_message = ?
            WHERE run_id = ? AND status = 'running'
            """,
            (
                completed_at.isoformat(),
                duration,
                error_message.strip(),
                run_id,
            ),
        )

    return get_run(database_path, run_id)


def list_runs(database_path, limit=50, status=None):
    """Retrieve recent pipeline executions."""

    if (
        isinstance(limit, bool)
        or not isinstance(limit, Integral)
        or not 1 <= limit <= 1000
    ):
        raise ValueError("limit must be between 1 and 1000.")

    if status is not None and status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status. Choose from {sorted(VALID_STATUSES)}."
        )

    initialize_history_db(database_path)

    query = """
        SELECT *
        FROM pipeline_runs
    """

    parameters = []

    if status is not None:
        query += " WHERE status = ?"
        parameters.append(status)

    query += " ORDER BY started_at DESC LIMIT ?"
    parameters.append(int(limit))

    with _database_connection(database_path) as connection:

        records = connection.execute(
            query,
            parameters,
        ).fetchall()

    return [
        _record_to_dict(record)
        for record in records
    ]
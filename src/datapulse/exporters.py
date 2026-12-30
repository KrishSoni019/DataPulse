"""Dataset export utilities for CSV and Parquet formats."""

import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json
import math
import shutil
from datetime import date, datetime


SUPPORTED_FORMATS = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".pq": "parquet",
}


def export_dataframe(
    dataframe: pd.DataFrame,
    output_path: str | Path,
    file_format: str | None = None,
    compression: str | None = "snappy",
    overwrite: bool = False,
) -> dict:
    """
    Export a Pandas DataFrame to CSV or Parquet.

    Features:
    - Automatic format detection from file extension.
    - CSV export without the Pandas index.
    - Parquet export using PyArrow.
    - Automatic creation of output directories.
    - Protection against accidental overwriting.
    - Temporary-file writing to avoid incomplete output files.

    Returns export metadata.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a Boolean.")

    path = Path(output_path).expanduser()

    if not path.suffix:
        raise ValueError("Output file must have a supported extension.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file extension: {extension}"
        )

    detected_format = SUPPORTED_FORMATS[extension]

    if file_format is None:
        selected_format = detected_format
    else:
        selected_format = file_format.lower()

        if selected_format not in {"csv", "parquet"}:
            raise ValueError(
                "Supported formats are CSV and Parquet."
            )

        if selected_format != detected_format:
            raise ValueError(
                "File format does not match the output extension."
            )

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {path}"
        )

    if path.exists() and path.is_dir():
        raise IsADirectoryError(
            f"Output path is a directory: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    # Create a temporary file in the same directory.
    # This keeps the final output safe from partial writes.
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}_",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:

        if selected_format == "csv":
            dataframe.to_csv(
                temporary_path,
                index=False,
                encoding="utf-8",
            )

        elif selected_format == "parquet":

            # Convert Pandas DataFrame to an Arrow Table.
            arrow_table = pa.Table.from_pandas(
                dataframe,
                preserve_index=False,
            )

            # Write compressed Parquet file.
            pq.write_table(
                arrow_table,
                temporary_path,
                compression=compression,
            )

        # Replace the destination only after a successful write.
        temporary_path.replace(path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "format": selected_format,
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "file_size_bytes": path.stat().st_size,
        "compression": (
            compression if selected_format == "parquet" else None
        ),
    }
    
def _to_json_safe(value):
    """Convert Pandas and NumPy values into JSON-compatible values."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (pd.Timestamp, datetime, date)):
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

    if isinstance(value, float) and not math.isfinite(value):
        return None

    # Convert NumPy scalar types into native Python types.
    if hasattr(value, "item"):
        return _to_json_safe(value.item())

    if isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError(
        f"Unsupported JSON value type: {type(value).__name__}"
    )


def export_quality_results(
    quality_result: dict,
    output_dir: str | Path,
    formats: tuple[str, ...] | list[str] = ("csv", "parquet"),
) -> dict:
    """
    Export the complete output of run_quality_pipeline().

    Exports:
        cleaned.csv / cleaned.parquet
        rejected.csv / rejected.parquet
        reports/quality_report.json

    Uses a staging directory so incomplete exports are not
    exposed as completed run directories.
    """

    if not isinstance(quality_result, dict):
        raise TypeError("quality_result must be a dictionary.")

    required_keys = {
        "cleaned_records",
        "rejected_records",
        "report",
    }

    if not required_keys.issubset(quality_result):
        raise ValueError("Quality result is missing required keys.")

    cleaned = quality_result["cleaned_records"]
    rejected = quality_result["rejected_records"]
    report = quality_result["report"]

    if not isinstance(cleaned, pd.DataFrame):
        raise TypeError("cleaned_records must be a DataFrame.")

    if not isinstance(rejected, pd.DataFrame):
        raise TypeError("rejected_records must be a DataFrame.")

    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary.")

    if isinstance(formats, str):
        formats = (formats,)

    if not isinstance(formats, (tuple, list)) or not formats:
        raise ValueError("formats must be a non-empty list or tuple.")

    selected_formats = list(dict.fromkeys(
        fmt.lower() for fmt in formats
        if isinstance(fmt, str)
    ))

    if len(selected_formats) != len(formats):
        raise ValueError("Every format must be a valid string.")

    if not set(selected_formats).issubset({"csv", "parquet"}):
        raise ValueError("Only CSV and Parquet formats are supported.")

    output_path = Path(output_dir).expanduser()

    # Avoid overwriting previous processing runs.
    if output_path.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write everything into a temporary staging directory.
    staging_dir = Path(tempfile.mkdtemp(
        prefix=f".{output_path.name}_",
        dir=output_path.parent,
    ))

    files = {}

    try:

        datasets = {
            "cleaned": cleaned,
            "rejected": rejected,
        }

        # Export both datasets in the requested formats.
        for dataset_name, dataframe in datasets.items():

            for file_format in selected_formats:

                relative_path = (
                    f"{dataset_name}.{file_format}"
                )

                temporary_output = (
                    staging_dir / relative_path
                )

                metadata = export_dataframe(
                    dataframe,
                    temporary_output,
                    file_format=file_format,
                )

                metadata["file_path"] = str(
                    (output_path / relative_path).resolve()
                )

                files[relative_path] = metadata

        # Generate the JSON quality report.
        report_directory = staging_dir / "reports"
        report_directory.mkdir(parents=True, exist_ok=True)

        report_path = report_directory / "quality_report.json"

        safe_report = _to_json_safe(report)

        report_path.write_text(
            json.dumps(
                safe_report,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        relative_report = "reports/quality_report.json"

        files[relative_report] = {
            "file_name": "quality_report.json",
            "file_path": str(
                (output_path / relative_report).resolve()
            ),
            "format": "json",
            "file_size_bytes": report_path.stat().st_size,
        }

        # Publish the completed run directory.
        staging_dir.rename(output_path)

    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "output_dir": str(output_path.resolve()),
        "formats": selected_formats,
        "files": files,
    }
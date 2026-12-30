"""Dataset export utilities for CSV and Parquet formats."""

import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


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
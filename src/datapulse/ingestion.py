"""Dataset upload persistence and readers for DataPulse's first milestone."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator
from uuid import uuid4
import re

import pandas as pd


SUPPORTED_SUFFIXES = {".csv", ".json", ".jsonl", ".ndjson"}
DEFAULT_CHUNK_SIZE = 10_000


class DatasetReadError(ValueError):
    """Raised when an uploaded dataset cannot be read as a tabular file."""


def _safe_filename(filename: str) -> str:
    """Return a safe basename while preserving a useful file extension."""
    name = Path(filename).name.strip()
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    name = name.strip("._")
    return name or "uploaded_dataset"


def save_uploaded_file(
    filename: str,
    content: bytes,
    raw_dir: str | Path = "data/raw",
) -> Path:
    """Save an uploaded file under a unique name without overwriting originals."""
    safe_name = _safe_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DatasetReadError(f"Unsupported file type '{suffix or 'no extension'}'. Use: {allowed}.")
    if not content:
        raise DatasetReadError("The uploaded file is empty.")

    destination_dir = Path(raw_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{uuid4().hex[:12]}_{safe_name}"
    destination.write_bytes(content)
    return destination


def _read_json_frame(path: Path) -> pd.DataFrame:
    """Read JSON Lines or a regular JSON array/object into a DataFrame."""
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)

    # A .json file may contain JSON Lines or a regular JSON array of records.
    try:
        return pd.read_json(path, lines=True)
    except ValueError:
        return pd.read_json(path)


def load_preview(path: str | Path, preview_rows: int = 100) -> pd.DataFrame:
    """Load a small preview for the dashboard."""
    source = Path(path)
    suffix = source.suffix.lower()
    try:
        if suffix == ".csv":
            frame = pd.read_csv(source, nrows=preview_rows, encoding="utf-8-sig")
        elif suffix in {".jsonl", ".ndjson"}:
            frame = pd.read_json(source, lines=True, nrows=preview_rows)
        elif suffix == ".json":
            frame = _read_json_frame(source).head(preview_rows)
        else:
            raise DatasetReadError(f"Unsupported file extension: {suffix}")
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
        if isinstance(exc, DatasetReadError):
            raise
        raise DatasetReadError(f"Could not read '{source.name}': {exc}") from exc

    if frame.empty or len(frame.columns) == 0:
        raise DatasetReadError("The file does not contain any tabular records or columns.")
    return frame


def iter_dataset_chunks(
    path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[pd.DataFrame]:
    """Yield DataFrame chunks from CSV or JSONL; regular JSON is sliced after load.

    CSV and JSONL are read incrementally. A regular JSON array is loaded by pandas
    before being sliced, so JSONL is preferred for larger newline-delimited files.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    source = Path(path)
    suffix = source.suffix.lower()
    if not source.exists() or not source.is_file():
        raise DatasetReadError(f"Dataset not found: {source}")

    try:
        if suffix == ".csv":
            reader = pd.read_csv(
                source,
                chunksize=chunk_size,
                encoding="utf-8-sig",
                on_bad_lines="error",
            )
            yield from reader
            return

        if suffix in {".jsonl", ".ndjson"}:
            reader = pd.read_json(source, lines=True, chunksize=chunk_size)
            yield from reader
            return

        if suffix == ".json":
            frame = _read_json_frame(source)
            if frame.empty:
                raise DatasetReadError("The JSON file contains no records.")
            for start in range(0, len(frame), chunk_size):
                yield frame.iloc[start : start + chunk_size].copy()
            return

        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DatasetReadError(f"Unsupported file type '{suffix}'. Use: {allowed}.")
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
        if isinstance(exc, DatasetReadError):
            raise
        raise DatasetReadError(f"Could not read '{source.name}': {exc}") from exc

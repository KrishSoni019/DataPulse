"""Data provenance and processing manifest utilities."""

import hashlib
import json
import math
import os
import tempfile

from datetime import date, datetime, timezone
from numbers import Integral, Real
from pathlib import Path

import pandas as pd


def _to_json_safe(value):
    """Convert common Python, Pandas and NumPy values to JSON values."""

    if value is None or value is pd.NA or value is pd.NaT:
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

    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None

    if hasattr(value, "item"):
        return _to_json_safe(value.item())

    if isinstance(value, str):
        return value

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def calculate_file_hash(file_path: str | Path) -> str:
    """
    Calculate SHA-256 checksum of a file.

    Reads the file in chunks to avoid loading it entirely into memory.
    """

    path = Path(file_path).expanduser()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def build_manifest(
    run_id: str,
    source_path: str | Path,
    export_metadata: dict,
    quality_report: dict,
    validation_rules: dict | None = None,
    cleaning_options: dict | None = None,
    software_version: str = "0.4.0-dev",
) -> dict:
    """
    Build a complete processing manifest.

    Records source metadata, processing configuration,
    quality metrics and exported file information.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    if not isinstance(export_metadata, dict):
        raise TypeError("export_metadata must be a dictionary.")

    if not isinstance(quality_report, dict):
        raise TypeError("quality_report must be a dictionary.")

    if not isinstance(validation_rules, (dict, type(None))):
        raise TypeError("validation_rules must be a dictionary.")

    if not isinstance(cleaning_options, (dict, type(None))):
        raise TypeError("cleaning_options must be a dictionary.")

    if (
        not isinstance(software_version, str)
        or not software_version.strip()
    ):
        raise ValueError("software_version must be a non-empty string.")

    source = Path(source_path).expanduser()

    if not source.exists() or not source.is_file():
        raise FileNotFoundError(
            f"Source file not found: {source}"
        )

    if not isinstance(export_metadata.get("files"), dict):
        raise ValueError(
            "export_metadata must contain a files dictionary."
        )

    if not isinstance(export_metadata.get("output_dir"), str):
        raise ValueError(
            "export_metadata must contain an output_dir."
        )

    source_info = {
        "file_name": source.name,
        "file_path": str(source.resolve()),
        "file_format": source.suffix.lower(),
        "file_size_bytes": source.stat().st_size,
        "sha256": calculate_file_hash(source),
    }

    manifest = {
        "manifest_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),

        "run_id": run_id,

        "software": {
            "name": "DataPulse",
            "version": software_version,
        },

        "source": source_info,

        "configuration": {
            "validation_rules": validation_rules or {},
            "cleaning_options": cleaning_options or {},
        },

        "processing": {
            "input_rows": quality_report.get("input_rows"),
            "clean_rows": quality_report.get("final_clean_rows"),
            "rejected_rows": quality_report.get("final_rejected_rows"),
            "quality_report": quality_report,
        },

        "outputs": export_metadata,
    }

    # Verify that the complete manifest can be serialized.
    return _to_json_safe(manifest)


def write_manifest(
    manifest: dict,
    output_path: str | Path,
    overwrite: bool = False,
) -> dict:
    """
    Save a processing manifest as JSON.

    Uses a temporary file before publishing the final output.
    """

    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary.")

    required_keys = {
        "manifest_version",
        "run_id",
        "source",
        "outputs",
    }

    if not required_keys.issubset(manifest):
        raise ValueError("Manifest is missing required fields.")

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a Boolean.")

    path = Path(output_path).expanduser()

    if path.suffix.lower() != ".json":
        raise ValueError("Manifest output must use .json extension.")

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists: {path}"
        )

    if path.exists() and path.is_dir():
        raise IsADirectoryError(
            f"Output path is a directory: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    safe_manifest = _to_json_safe(manifest)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            json.dump(
                safe_manifest,
                temporary_file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        # Publish only after the JSON is completely written.
        if not overwrite:
            # Atomic creation without replacing an existing file.
            os.link(temporary_path, path)
            temporary_path.unlink()
        else:
            os.replace(temporary_path, path)

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "format": "json",
    }


def load_manifest(file_path: str | Path) -> dict:
    """Load and validate a saved JSON processing manifest."""

    path = Path(file_path).expanduser()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    if path.suffix.lower() != ".json":
        raise ValueError("Manifest must be a JSON file.")

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must contain a JSON object.")

    required_keys = {
        "manifest_version",
        "run_id",
        "source",
        "outputs",
    }

    if not required_keys.issubset(manifest):
        raise ValueError("Invalid manifest structure.")

    return manifest
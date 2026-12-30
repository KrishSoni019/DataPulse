import json

import numpy as np
import pandas as pd
import pytest

from datapulse.manifest import (
    calculate_file_hash,
    build_manifest,
    write_manifest,
    load_manifest,
)


def create_source_file(tmp_path):
    source = tmp_path / "customers.csv"

    source.write_text(
        "id,name\n1,Rahul\n2,Priya\n",
        encoding="utf-8",
    )

    return source


def sample_export_metadata():
    return {
        "output_dir": "data/processed/run_001",
        "formats": ["csv", "parquet"],
        "files": {
            "cleaned.csv": {
                "row_count": 2,
                "format": "csv",
            },
            "rejected.csv": {
                "row_count": 1,
                "format": "csv",
            },
        },
    }


def sample_quality_report():
    return {
        "input_rows": np.int64(3),
        "final_clean_rows": 2,
        "final_rejected_rows": 1,
        "quality_score": 92.5,
        "generated_at": pd.Timestamp("2026-12-31"),
    }


def test_calculates_sha256_file_hash(tmp_path):
    source = create_source_file(tmp_path)

    result = calculate_file_hash(source)

    assert len(result) == 64
    assert result == calculate_file_hash(source)


def test_builds_complete_manifest(tmp_path):
    source = create_source_file(tmp_path)

    manifest = build_manifest(
        run_id="run_001",
        source_path=source,
        export_metadata=sample_export_metadata(),
        quality_report=sample_quality_report(),
        validation_rules={"required_columns": ["id"]},
        cleaning_options={"trim_whitespace": True},
    )

    assert manifest["run_id"] == "run_001"
    assert manifest["software"]["name"] == "DataPulse"
    assert manifest["source"]["file_name"] == "customers.csv"
    assert len(manifest["source"]["sha256"]) == 64

    assert manifest["processing"]["input_rows"] == 3
    assert manifest["processing"]["clean_rows"] == 2
    assert manifest["processing"]["rejected_rows"] == 1

    assert manifest["configuration"]["validation_rules"][
        "required_columns"
    ] == ["id"]


def test_converts_pandas_and_numpy_values(tmp_path):
    source = create_source_file(tmp_path)

    manifest = build_manifest(
        run_id="run_002",
        source_path=source,
        export_metadata=sample_export_metadata(),
        quality_report=sample_quality_report(),
    )

    json_content = json.dumps(manifest, allow_nan=False)

    assert "2026-12-31T00:00:00" in json_content
    assert '"input_rows": 3' in json_content


def test_rejects_missing_source_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_manifest(
            run_id="run_003",
            source_path=tmp_path / "missing.csv",
            export_metadata=sample_export_metadata(),
            quality_report={},
        )


def test_writes_and_loads_manifest(tmp_path):
    source = create_source_file(tmp_path)

    manifest = build_manifest(
        run_id="run_004",
        source_path=source,
        export_metadata=sample_export_metadata(),
        quality_report=sample_quality_report(),
    )

    output = tmp_path / "reports" / "manifest.json"

    metadata = write_manifest(manifest, output)
    loaded = load_manifest(output)

    assert output.exists()
    assert metadata["format"] == "json"
    assert loaded["run_id"] == "run_004"
    assert loaded["source"]["file_name"] == "customers.csv"


def test_prevents_manifest_overwrite(tmp_path):
    source = create_source_file(tmp_path)

    manifest = build_manifest(
        run_id="run_005",
        source_path=source,
        export_metadata=sample_export_metadata(),
        quality_report=sample_quality_report(),
    )

    output = tmp_path / "manifest.json"

    write_manifest(manifest, output)

    with pytest.raises(FileExistsError):
        write_manifest(manifest, output)


def test_allows_explicit_manifest_overwrite(tmp_path):
    source = create_source_file(tmp_path)

    manifest = build_manifest(
        run_id="run_006",
        source_path=source,
        export_metadata=sample_export_metadata(),
        quality_report=sample_quality_report(),
    )

    output = tmp_path / "manifest.json"

    write_manifest(manifest, output)

    updated = dict(manifest)
    updated["run_id"] = "run_007"

    write_manifest(updated, output, overwrite=True)

    loaded = load_manifest(output)

    assert loaded["run_id"] == "run_007"


def test_rejects_invalid_manifest_structure(tmp_path):
    output = tmp_path / "invalid.json"

    output.write_text(
        json.dumps({"run_id": "run_008"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(output)
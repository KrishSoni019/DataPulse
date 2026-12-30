import pandas as pd
import pytest

from datapulse.ingestion import (
    DatasetReadError,
    iter_dataset_chunks,
    load_preview,
    save_uploaded_file,
)


def test_save_uploaded_file_rejects_unsupported_extension(tmp_path):
    with pytest.raises(DatasetReadError, match="Unsupported file type"):
        save_uploaded_file("notes.txt", b"hello", tmp_path)


def test_csv_is_read_in_chunks(tmp_path):
    source = tmp_path / "sample.csv"
    pd.DataFrame({"id": range(7), "name": [f"user_{i}" for i in range(7)]}).to_csv(
        source, index=False
    )

    chunks = list(iter_dataset_chunks(source, chunk_size=3))

    assert [len(chunk) for chunk in chunks] == [3, 3, 1]
    assert sum(len(chunk) for chunk in chunks) == 7


def test_jsonl_is_read_in_chunks(tmp_path):
    source = tmp_path / "sample.jsonl"
    source.write_text(
        '{"id": 1, "name": "A"}\n{"id": 2, "name": "B"}\n{"id": 3, "name": "C"}\n',
        encoding="utf-8",
    )

    chunks = list(iter_dataset_chunks(source, chunk_size=2))

    assert [len(chunk) for chunk in chunks] == [2, 1]


def test_load_preview_returns_limited_rows(tmp_path):
    source = tmp_path / "sample.csv"
    pd.DataFrame({"id": range(10)}).to_csv(source, index=False)

    preview = load_preview(source, preview_rows=4)

    assert len(preview) == 4
    assert list(preview.columns) == ["id"]

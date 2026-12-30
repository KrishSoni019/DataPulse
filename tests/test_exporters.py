import pandas as pd
import pytest

from datapulse.exporters import export_dataframe


def sample_dataframe():
    return pd.DataFrame({
        "customer": ["Rahul", "Priya", "Amit"],
        "amount": [1500, 2500, 1800],
        "city": ["Pune", "Mumbai", "Navsari"],
    }, index=[10, 20, 30])


def test_exports_dataframe_to_csv(tmp_path):
    df = sample_dataframe()

    output = tmp_path / "customers.csv"

    result = export_dataframe(df, output)

    assert output.exists()
    assert result["format"] == "csv"
    assert result["row_count"] == 3
    assert result["column_count"] == 3
    assert result["file_size_bytes"] > 0

    loaded = pd.read_csv(output)

    expected = df.reset_index(drop=True)

    pd.testing.assert_frame_equal(loaded, expected)


def test_exports_dataframe_to_parquet(tmp_path):
    df = sample_dataframe()

    output = tmp_path / "customers.parquet"

    result = export_dataframe(df, output)

    assert output.exists()
    assert result["format"] == "parquet"
    assert result["compression"] == "snappy"

    loaded = pd.read_parquet(output)

    expected = df.reset_index(drop=True)

    pd.testing.assert_frame_equal(loaded, expected)


def test_creates_missing_output_directories(tmp_path):
    df = sample_dataframe()

    output = (
        tmp_path / "processed" / "exports" / "customers.csv"
    )

    result = export_dataframe(df, output)

    assert output.exists()
    assert result["row_count"] == 3


def test_rejects_unsupported_extension(tmp_path):
    df = sample_dataframe()

    output = tmp_path / "customers.json"

    with pytest.raises(ValueError):
        export_dataframe(df, output)


def test_rejects_non_dataframe_input(tmp_path):
    output = tmp_path / "customers.csv"

    with pytest.raises(TypeError):
        export_dataframe([1, 2, 3], output)


def test_prevents_accidental_overwrite(tmp_path):
    df = sample_dataframe()

    output = tmp_path / "customers.csv"

    export_dataframe(df, output)

    with pytest.raises(FileExistsError):
        export_dataframe(df, output)


def test_allows_explicit_overwrite(tmp_path):
    df = sample_dataframe()

    output = tmp_path / "customers.csv"

    export_dataframe(df, output)

    updated = pd.DataFrame({
        "customer": ["Neha"],
        "amount": [5000],
        "city": ["Delhi"],
    })

    result = export_dataframe(
        updated,
        output,
        overwrite=True,
    )

    loaded = pd.read_csv(output)

    assert result["row_count"] == 1
    assert len(loaded) == 1
    assert loaded.loc[0, "customer"] == "Neha"
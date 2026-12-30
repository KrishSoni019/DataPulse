import pandas as pd
import pytest

from datapulse.cleaning import clean_dataset


def test_trims_whitespace_and_normalizes_empty_values():
    df = pd.DataFrame({
        "name": [" Rahul ", "  ", "Priya"]
    })

    cleaned, report = clean_dataset(df)

    assert cleaned.loc[0, "name"] == "Rahul"
    assert pd.isna(cleaned.loc[1, "name"])
    assert report["trimmed_values"] == 2
    assert report["empty_strings_normalized"] == 1


def test_fills_missing_numeric_values_with_mean():
    df = pd.DataFrame({
        "amount": [100.0, None, 300.0]
    })

    cleaned, report = clean_dataset(
        df,
        {"missing_values": {"amount": "mean"}}
    )

    assert cleaned["amount"].tolist() == [100.0, 200.0, 300.0]
    assert report["filled_values"]["amount"] == 1


def test_fills_missing_values_with_custom_value():
    df = pd.DataFrame({
        "city": ["Pune", None, "Mumbai"]
    })

    cleaned, report = clean_dataset(
        df,
        {
            "missing_values": {
                "city": {
                    "strategy": "fill_value",
                    "value": "Unknown"
                }
            }
        }
    )

    assert cleaned.loc[1, "city"] == "Unknown"
    assert report["filled_values"]["city"] == 1


def test_drops_rows_with_missing_values():
    df = pd.DataFrame({
        "name": ["Rahul", None, "Priya"],
        "age": [22, 23, 24]
    })

    cleaned, report = clean_dataset(
        df,
        {"missing_values": {"name": "drop_rows"}}
    )

    assert len(cleaned) == 2
    assert report["rows_before"] == 3
    assert report["rows_after"] == 2


def test_original_dataframe_is_not_modified():
    df = pd.DataFrame({
        "name": [" Rahul ", None]
    })

    original = df.copy(deep=True)

    clean_dataset(df)

    pd.testing.assert_frame_equal(df, original)


def test_rejects_unknown_cleaning_strategy():
    df = pd.DataFrame({
        "amount": [100, None]
    })

    with pytest.raises(ValueError):
        clean_dataset(
            df,
            {"missing_values": {"amount": "unknown"}}
        )
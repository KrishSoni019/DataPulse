import pandas as pd
import pytest

from datapulse.outliers import detect_outliers_iqr


def test_detects_high_numerical_outlier():
    df = pd.DataFrame({
        "amount": [10, 11, 12, 13, 100]
    })

    result = detect_outliers_iqr(df)

    assert result["total_outliers"] == 1
    assert result["outliers"][0]["value"] == 100
    assert result["columns"][0]["outlier_count"] == 1


def test_handles_dataset_without_outliers():
    df = pd.DataFrame({
        "amount": [10, 11, 12, 13, 14]
    })

    result = detect_outliers_iqr(df)

    assert result["total_outliers"] == 0
    assert result["outliers"] == []


def test_ignores_missing_and_non_finite_values():
    df = pd.DataFrame({
        "amount": [10, 11, None, 12, 13, 100, float("inf")]
    })

    result = detect_outliers_iqr(df)

    column = result["columns"][0]

    assert column["count"] == 5
    assert column["excluded_count"] == 2
    assert column["outlier_count"] == 1


def test_skips_non_numeric_and_boolean_columns():
    df = pd.DataFrame({
        "name": ["Rahul", "Priya", "Amit"],
        "active": [True, False, True],
        "amount": [10, 11, 12],
    })

    result = detect_outliers_iqr(df)

    assert result["numeric_column_count"] == 1
    assert result["skipped_columns"] == ["name", "active"]


def test_rejects_invalid_multiplier():
    df = pd.DataFrame({
        "amount": [10, 20, 30]
    })

    with pytest.raises(ValueError):
        detect_outliers_iqr(df, multiplier=-1)


def test_rejects_missing_column():
    df = pd.DataFrame({
        "amount": [10, 20, 30]
    })

    with pytest.raises(KeyError):
        detect_outliers_iqr(df, columns=["unknown"])


def test_rejects_non_numeric_selected_column():
    df = pd.DataFrame({
        "customer": ["Rahul", "Priya"]
    })

    with pytest.raises(ValueError):
        detect_outliers_iqr(df, columns=["customer"])
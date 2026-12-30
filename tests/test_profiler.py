import pandas as pd
import pytest
from datapulse.profiler import (
    analyze_missing_values,
    detect_schema,
)
from datapulse.profiler import detect_schema


def test_detect_schema_identifies_basic_types():
    dataframe = pd.DataFrame({
        "order_id": [101, 102, 103],
        "customer": ["Rahul", "Priya", "Amit"],
        "amount": [1500.5, 2200.0, 900.0],
        "active": [True, False, True],
    })

    result = detect_schema(dataframe)

    types = {
        column["column_name"]: column["inferred_type"]
        for column in result["columns"]
    }

    assert result["row_count"] == 3
    assert result["column_count"] == 4
    assert types["order_id"] == "integer"
    assert types["customer"] == "string"
    assert types["amount"] == "numeric"
    assert types["active"] == "boolean"


def test_detect_schema_handles_empty_dataframe():
    dataframe = pd.DataFrame()

    result = detect_schema(dataframe)

    assert result["row_count"] == 0
    assert result["column_count"] == 0
    assert result["columns"] == []


def test_detect_schema_handles_null_only_column():
    dataframe = pd.DataFrame({
        "customer": [None, None, None]
    })

    result = detect_schema(dataframe)

    assert result["columns"][0]["inferred_type"] == "unknown"


def test_detect_schema_rejects_non_dataframe():
    with pytest.raises(TypeError):
        detect_schema([1, 2, 3])

def test_detects_null_and_empty_values():
    dataframe = pd.DataFrame({
        "customer": ["Rahul", None, "", "  ", "Priya"]
    })

    result = analyze_missing_values(dataframe)

    column = result["columns"][0]

    assert column["null_count"] == 1
    assert column["empty_string_count"] == 2
    assert column["missing_count"] == 3
    assert column["missing_percentage"] == 60.0


def test_detects_missing_values_in_numeric_column():
    dataframe = pd.DataFrame({
        "amount": [100, None, 300, 400]
    })

    result = analyze_missing_values(dataframe)

    column = result["columns"][0]

    assert column["null_count"] == 1
    assert column["missing_count"] == 1
    assert column["missing_percentage"] == 25.0


def test_handles_dataset_without_missing_values():
    dataframe = pd.DataFrame({
        "name": ["Rahul", "Priya", "Amit"]
    })

    result = analyze_missing_values(dataframe)

    assert result["total_missing_cells"] == 0
    assert result["overall_missing_percentage"] == 0.0


def test_handles_empty_dataframe():
    dataframe = pd.DataFrame({
        "name": pd.Series(dtype="object")
    })

    result = analyze_missing_values(dataframe)

    assert result["row_count"] == 0
    assert result["total_missing_cells"] == 0
    assert result["overall_missing_percentage"] is None
    assert result["columns"][0]["missing_percentage"] is None

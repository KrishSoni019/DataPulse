import pandas as pd
import pytest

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

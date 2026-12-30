import pandas as pd
import pytest

from datapulse.profiler import (
    analyze_cardinality,
    analyze_missing_values,
    analyze_numerical_statistics,
    detect_schema,
    generate_profile_report,
)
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

def test_calculates_unique_and_repeated_values():
    dataframe = pd.DataFrame({
        "customer": [
            "Rahul", "Priya", "Rahul", "Amit", "Priya"
        ]
    })

    result = analyze_cardinality(dataframe)
    column = result["columns"][0]

    assert column["total_count"] == 5
    assert column["non_missing_count"] == 5
    assert column["unique_count"] == 3
    assert column["repeated_occurrences"] == 2
    assert column["distinct_percentage"] == 60.0


def test_excludes_missing_and_empty_values():
    dataframe = pd.DataFrame({
        "customer": ["Rahul", None, "", "  ", "Priya"]
    })

    result = analyze_cardinality(dataframe)
    column = result["columns"][0]

    assert column["non_missing_count"] == 2
    assert column["unique_count"] == 2
    assert column["repeated_occurrences"] == 0


def test_identifies_high_cardinality_column():
    dataframe = pd.DataFrame({
        "email": [f"user{i}@example.com" for i in range(10)]
    })

    result = analyze_cardinality(dataframe)
    column = result["columns"][0]

    assert column["distinct_percentage"] == 100.0
    assert column["high_cardinality"] is True


def test_handles_all_missing_values():
    dataframe = pd.DataFrame({
        "name": [None, "", "   "]
    })

    result = analyze_cardinality(dataframe)
    column = result["columns"][0]

    assert column["unique_count"] == 0
    assert column["repeated_occurrences"] == 0
    assert column["distinct_percentage"] is None
    assert column["high_cardinality"] is False


def test_cardinality_handles_empty_dataframe():
    dataframe = pd.DataFrame()

    result = analyze_cardinality(dataframe)

    assert result["row_count"] == 0
    assert result["column_count"] == 0
    assert result["columns"] == []
def test_calculates_numerical_statistics():
    dataframe = pd.DataFrame({
        "amount": [1000, 2000, 3000, 4000, 5000]
    })

    result = analyze_numerical_statistics(dataframe)
    column = result["columns"][0]

    assert column["count"] == 5
    assert column["mean"] == 3000.0
    assert column["median"] == 3000.0
    assert column["min"] == 1000
    assert column["max"] == 5000
    assert column["q1"] == 2000.0
    assert column["q3"] == 4000.0
    assert column["iqr"] == 2000.0


def test_excludes_missing_values_from_statistics():
    dataframe = pd.DataFrame({
        "amount": [100, None, 300, 400]
    })

    result = analyze_numerical_statistics(dataframe)
    column = result["columns"][0]

    assert column["count"] == 3
    assert column["missing_count"] == 1
    assert column["mean"] == pytest.approx(800 / 3)


def test_skips_non_numeric_and_boolean_columns():
    dataframe = pd.DataFrame({
        "name": ["Rahul", "Priya"],
        "active": [True, False],
        "amount": [100, 200],
    })

    result = analyze_numerical_statistics(dataframe)

    assert result["numeric_column_count"] == 1
    assert result["columns"][0]["column_name"] == "amount"
    assert result["non_numeric_columns"] == ["name", "active"]


def test_handles_all_missing_numeric_column():
    dataframe = pd.DataFrame({
        "amount": pd.Series([None, None], dtype="float64")
    })

    result = analyze_numerical_statistics(dataframe)
    column = result["columns"][0]

    assert column["count"] == 0
    assert column["mean"] is None
    assert column["median"] is None
    assert column["std"] is None


def test_handles_single_numeric_value():
    dataframe = pd.DataFrame({
        "amount": [500]
    })

    result = analyze_numerical_statistics(dataframe)
    column = result["columns"][0]

    assert column["mean"] == 500
    assert column["median"] == 500
    assert column["std"] is None

def test_generates_complete_profile_report():
    dataframe = pd.DataFrame({
        "amount": [100, None, 300],
        "customer": ["Rahul", "Priya", "Rahul"],
    })

    report = generate_profile_report(dataframe)

    assert "schema" in report
    assert "missing_values" in report
    assert "cardinality" in report
    assert "numerical_statistics" in report

    assert report["schema"]["row_count"] == 3
    assert report["schema"]["column_count"] == 2


def test_integrated_report_contains_correct_missing_values():
    dataframe = pd.DataFrame({
        "amount": [100, None, 300]
    })

    report = generate_profile_report(dataframe)

    column = report["missing_values"]["columns"][0]

    assert column["missing_count"] == 1
    assert column["missing_percentage"] == 33.33


def test_integrated_report_handles_empty_dataframe():
    dataframe = pd.DataFrame()

    report = generate_profile_report(dataframe)

    assert report["schema"]["row_count"] == 0
    assert report["cardinality"]["columns"] == []
    assert report["numerical_statistics"]["numeric_column_count"] == 0


def test_integrated_report_rejects_invalid_input():
    with pytest.raises(TypeError):
        generate_profile_report([1, 2, 3])

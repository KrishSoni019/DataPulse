
"""Dataset schema detection utilities for DataPulse."""

from __future__ import annotations

import pandas as pd
from pandas.api import types as ptypes


def _infer_column_type(series: pd.Series) -> str:
    """Infer a readable type for a Pandas Series."""

    values = series.dropna()

    if values.empty:
        return "unknown"

    if ptypes.is_bool_dtype(series.dtype):
        return "boolean"

    if ptypes.is_integer_dtype(series.dtype):
        return "integer"

    if ptypes.is_float_dtype(series.dtype):
        return "numeric"

    if ptypes.is_datetime64_any_dtype(series.dtype):
        return "datetime"

    if ptypes.is_numeric_dtype(series.dtype):
        return "numeric"

    inferred = pd.api.types.infer_dtype(values, skipna=True)

    type_mapping = {
        "integer": "integer",
        "mixed-integer": "mixed",
        "floating": "numeric",
        "mixed-integer-float": "numeric",
        "decimal": "numeric",
        "boolean": "boolean",
        "string": "string",
        "unicode": "string",
        "bytes": "string",
        "datetime": "datetime",
        "datetime64": "datetime",
        "date": "datetime",
        "empty": "unknown",
    }

    return type_mapping.get(inferred, "mixed")


def detect_schema(dataframe: pd.DataFrame) -> dict:
    """Generate a basic schema report for a DataFrame."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    columns = []

    for position in range(len(dataframe.columns)):
        column_name = dataframe.columns[position]
        series = dataframe.iloc[:, position]

        columns.append({
            "position": position,
            "column_name": str(column_name),
            "pandas_dtype": str(series.dtype),
            "inferred_type": _infer_column_type(series),
        })

    return {
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "columns": columns,
    }

def analyze_missing_values(dataframe: pd.DataFrame) -> dict:
    """
    Analyse missing values in every DataFrame column.

    Missing values include:
    - NULL / NaN / None / pd.NA
    - Empty strings
    - Whitespace-only strings
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    row_count = len(dataframe)
    columns = []
    total_missing_cells = 0

    for position in range(len(dataframe.columns)):

        column_name = dataframe.columns[position]
        series = dataframe.iloc[:, position]

        # Detect actual null values
        null_mask = series.isna()

        # Detect empty or whitespace-only strings
        empty_mask = series.map(
            lambda value: (
                isinstance(value, str) and value.strip() == ""
            )
        )

        # Combine both types without double counting
        missing_mask = null_mask | empty_mask

        null_count = int(null_mask.sum())
        empty_count = int(empty_mask.sum())
        missing_count = int(missing_mask.sum())

        # Calculate missing percentage
        missing_percentage = (
            round((missing_count / row_count) * 100, 2)
            if row_count > 0
            else None
        )

        total_missing_cells += missing_count

        columns.append({
            "position": position,
            "column_name": str(column_name),
            "null_count": null_count,
            "empty_string_count": empty_count,
            "missing_count": missing_count,
            "missing_percentage": missing_percentage,
        })

    total_cells = row_count * len(dataframe.columns)

    overall_missing_percentage = (
        round((total_missing_cells / total_cells) * 100, 2)
        if total_cells > 0
        else None
    )

    return {
        "row_count": row_count,
        "column_count": len(dataframe.columns),
        "total_missing_cells": total_missing_cells,
        "overall_missing_percentage": overall_missing_percentage,
        "columns": columns,
    }


def analyze_cardinality(
    dataframe: pd.DataFrame,
    top_n: int = 5,
    high_cardinality_threshold: float = 0.8,
    minimum_non_missing_values: int = 10,
) -> dict:
    """
    Analyse unique and repeated values in each column.

    Empty strings, whitespace-only strings and NULL values
    are excluded from cardinality calculations.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if not 0 <= high_cardinality_threshold <= 1:
        raise ValueError(
            "high_cardinality_threshold must be between 0 and 1."
        )

    if minimum_non_missing_values < 1:
        raise ValueError(
            "minimum_non_missing_values must be at least 1."
        )

    columns = []

    for position in range(len(dataframe.columns)):
        column_name = dataframe.columns[position]
        series = dataframe.iloc[:, position]

        # Identify missing values consistently
        missing_mask = series.isna() | series.map(
            lambda value: (
                isinstance(value, str) and value.strip() == ""
            )
        )

        valid_values = series.loc[~missing_mask]

        total_count = len(series)
        non_missing_count = len(valid_values)

        try:
            unique_count = int(valid_values.nunique())
            frequency = valid_values.value_counts().head(top_n)
        except TypeError as exc:
            raise ValueError(
                f"Column '{column_name}' contains non-scalar "
                "values that cannot be analysed."
            ) from exc

        repeated_occurrences = non_missing_count - unique_count

        distinct_percentage = (
            round((unique_count / non_missing_count) * 100, 2)
            if non_missing_count > 0
            else None
        )

        # High cardinality is a configurable heuristic
        high_cardinality = (
            non_missing_count >= minimum_non_missing_values
            and unique_count / non_missing_count
            >= high_cardinality_threshold
        )

        top_values = []

        for value, count in frequency.items():
            if hasattr(value, "item"):
                value = value.item()

            top_values.append({
                "value": value,
                "count": int(count),
            })

        columns.append({
            "position": position,
            "column_name": str(column_name),
            "total_count": total_count,
            "non_missing_count": non_missing_count,
            "unique_count": unique_count,
            "repeated_occurrences": repeated_occurrences,
            "distinct_percentage": distinct_percentage,
            "high_cardinality": high_cardinality,
            "top_values": top_values,
        })

    return {
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "columns": columns,
    }

def analyze_numerical_statistics(dataframe: pd.DataFrame) -> dict:
    """
    Calculate descriptive statistics for numerical columns.

    Missing values are excluded from calculations.
    Boolean and non-numeric columns are skipped.
    Standard deviation uses the sample formula (ddof=1).
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    numerical_columns = []
    non_numeric_columns = []

    for position, column_name in enumerate(dataframe.columns):
        series = dataframe.iloc[:, position]

        # Exclude non-numeric, Boolean and complex columns
        if (
            not ptypes.is_numeric_dtype(series.dtype)
            or ptypes.is_bool_dtype(series.dtype)
            or ptypes.is_complex_dtype(series.dtype)
        ):
            non_numeric_columns.append(str(column_name))
            continue

        values = series.dropna()
        count = int(values.count())

        missing_count = int(series.isna().sum())

        if count > 0:
            mean = values.mean()
            median = values.median()
            minimum = values.min()
            maximum = values.max()
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            std = values.std(ddof=1) if count > 1 else None
            iqr = q3 - q1

            def to_python_number(value):
                if value is None or pd.isna(value):
                    return None

                if hasattr(value, "item"):
                    return value.item()

                return value

            mean = to_python_number(mean)
            median = to_python_number(median)
            std = to_python_number(std)
            minimum = to_python_number(minimum)
            maximum = to_python_number(maximum)
            q1 = to_python_number(q1)
            q3 = to_python_number(q3)
            iqr = to_python_number(iqr)

        else:
            mean = median = std = None
            minimum = maximum = None
            q1 = q3 = iqr = None

        numerical_columns.append({
            "position": position,
            "column_name": str(column_name),
            "count": count,
            "missing_count": missing_count,
            "mean": mean,
            "median": median,
            "std": std,
            "min": minimum,
            "max": maximum,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
        })

    return {
        "row_count": len(dataframe),
        "numeric_column_count": len(numerical_columns),
        "columns": numerical_columns,
        "non_numeric_columns": non_numeric_columns,
    }

def generate_profile_report(dataframe: pd.DataFrame) -> dict:
    """
    Generate a complete dataset profiling report
    by combining all profiling modules.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    report = {
        "schema": detect_schema(dataframe),
        "missing_values": analyze_missing_values(dataframe),
        "cardinality": analyze_cardinality(dataframe),
        "numerical_statistics": analyze_numerical_statistics(dataframe),
    }

    return report

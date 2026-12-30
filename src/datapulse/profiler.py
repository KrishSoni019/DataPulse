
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

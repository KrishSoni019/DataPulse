"""Numerical outlier detection utilities."""

import math
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api import types as ptypes


def detect_outliers_iqr(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    multiplier: float = 1.5
) -> dict:
    """
    Detect numerical outliers using the IQR method.

    Outliers are identified but never automatically removed.
    Boolean and non-numeric columns are excluded.
    Non-finite values are excluded from calculations.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, Real)
        or not math.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError("multiplier must be a positive finite number.")
    if columns is not None:
        if not isinstance(columns, list) or not columns:
            raise ValueError("columns must be a non-empty list.")

        missing = [
            column for column in columns
            if column not in dataframe.columns
        ]

        if missing:
            raise KeyError(f"Columns not found: {missing}")

        selected_columns = list(dict.fromkeys(columns))
        skipped_columns = []

    else:
        selected_columns = []
        skipped_columns = []

        for column in dataframe.columns:
            series = dataframe[column]

            if (
                ptypes.is_numeric_dtype(series.dtype)
                and not ptypes.is_bool_dtype(series.dtype)
                and not ptypes.is_complex_dtype(series.dtype)
            ):
                selected_columns.append(column)
            else:
                skipped_columns.append(str(column))

    summaries = []
    outlier_records = []

    for column in selected_columns:

        series = dataframe[column]

        if (
            not ptypes.is_numeric_dtype(series.dtype)
            or ptypes.is_bool_dtype(series.dtype)
            or ptypes.is_complex_dtype(series.dtype)
        ):
            if columns is not None:
                raise ValueError(
                    f"Column '{column}' must be numeric and non-Boolean."
                )

            skipped_columns.append(str(column))
            continue

        values = series.dropna()

        finite_mask = np.isfinite(values)
        finite_values = values.loc[finite_mask]

        count = len(finite_values)
        excluded_count = len(series) - count

        if count == 0:
            summaries.append({
                "column_name": str(column),
                "count": 0,
                "excluded_count": excluded_count,
                "q1": None,
                "q3": None,
                "iqr": None,
                "lower_bound": None,
                "upper_bound": None,
                "outlier_count": 0,
            })
            continue

        q1 = float(finite_values.quantile(0.25))
        q3 = float(finite_values.quantile(0.75))

        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        mask = (
            (finite_values < lower_bound)
            | (finite_values > upper_bound)
        )

        outliers = finite_values.loc[mask]

        for position, value in outliers.items():
            outlier_records.append({
                "row_index": str(position),
                "column_name": str(column),
                "value": float(value),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
            })

        summaries.append({
            "column_name": str(column),
            "count": count,
            "excluded_count": excluded_count,
            "q1": q1,
            "q3": q3,
            "iqr": float(iqr),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "outlier_count": len(outliers),
        })

    return {
        "row_count": len(dataframe),
        "multiplier": float(multiplier),
        "numeric_column_count": len(summaries),
        "total_outliers": len(outlier_records),
        "columns": summaries,
        "outliers": outlier_records,
        "skipped_columns": skipped_columns,
    }
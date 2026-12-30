"""Dataset cleaning and normalization utilities."""

import pandas as pd
from pandas.api import types as ptypes

from datapulse.validation import is_missing


SUPPORTED_STRATEGIES = {
    "keep",
    "drop_rows",
    "fill_value",
    "mean",
    "median",
    "mode",
}


def clean_dataset(
    dataframe: pd.DataFrame,
    options: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """
    Clean a dataset using user-selected strategies.

    Returns:
        cleaned_dataframe, cleaning_report
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if options is None:
        options = {}

    if not isinstance(options, dict):
        raise TypeError("Cleaning options must be a dictionary.")

    missing_options = options.get("missing_values", {})

    if not isinstance(missing_options, dict):
        raise ValueError("missing_values must be a dictionary.")

    cleaned = dataframe.copy(deep=True)

    rows_before = len(cleaned)
    trimmed_values = 0
    normalized_empty_values = 0

    filled_values = {}
    dropped_rows = {}
    applied_strategies = {}

    # 1. Trim whitespace
    if options.get("trim_whitespace", True):
        for column in cleaned.columns:

            def trim(value):
                nonlocal trimmed_values

                if isinstance(value, str):
                    updated = value.strip()

                    if updated != value:
                        trimmed_values += 1

                    return updated

                return value

            cleaned[column] = cleaned[column].map(trim)

    # 2. Normalize empty strings
    if options.get("empty_strings_to_null", True):
        for column in cleaned.columns:
            mask = cleaned[column].map(
                lambda value: (
                    isinstance(value, str) and value == ""
                )
            ).astype(bool)

            count = int(mask.to_numpy(dtype=bool).sum())
            normalized_empty_values += count

            if count:
                cleaned.loc[mask, column] = pd.NA

    # 3. Apply missing-value strategies
    for column, config in missing_options.items():

        if column not in cleaned.columns:
            raise KeyError(f"Column '{column}' does not exist.")

        if isinstance(config, str):
            strategy = config
        elif isinstance(config, dict):
            strategy = config.get("strategy", "keep")
        else:
            raise ValueError(
                f"Invalid cleaning configuration for '{column}'."
            )

        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(f"Unsupported strategy: {strategy}")

        applied_strategies[column] = strategy

        missing_mask = cleaned[column].map(is_missing).astype(bool)
        before = int(missing_mask.to_numpy(dtype=bool).sum())

        if strategy == "keep" or before == 0:
            continue

        if strategy == "drop_rows":
            mask = cleaned[column].map(is_missing).astype(bool)
            dropped_rows[column] = int(mask.to_numpy(dtype=bool).sum())
            cleaned = cleaned.loc[~mask].copy()
            continue

        if strategy == "fill_value":
            if not isinstance(config, dict) or "value" not in config:
                raise ValueError(
                    f"fill_value requires a value for '{column}'."
                )

            replacement = config["value"]

            if is_missing(replacement):
                raise ValueError("Fill value cannot be missing.")

        elif strategy in {"mean", "median"}:
            if not ptypes.is_numeric_dtype(cleaned[column].dtype):
                raise ValueError(
                    f"{strategy} requires numeric column '{column}'."
                )

            replacement = (
                cleaned[column].mean()
                if strategy == "mean"
                else cleaned[column].median()
            )

            if pd.isna(replacement):
                raise ValueError(
                    f"Cannot calculate {strategy} for '{column}'."
                )

        else:
            modes = cleaned[column].dropna().mode()

            if modes.empty:
                raise ValueError(
                    f"Cannot calculate mode for '{column}'."
                )

            replacement = modes.iloc[0]

        cleaned[column] = cleaned[column].map(
            lambda value: (
                replacement if is_missing(value) else value
            )
        )

        filled_values[column] = before

    report = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "trimmed_values": trimmed_values,
        "empty_strings_normalized": normalized_empty_values,
        "filled_values": filled_values,
        "dropped_rows": dropped_rows,
        "applied_strategies": applied_strategies,
    }

    return cleaned, report
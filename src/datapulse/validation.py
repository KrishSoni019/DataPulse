
"""Configurable dataset validation engine."""

import math
import re
from numbers import Integral, Real

import pandas as pd


EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)

SUPPORTED_TYPES = {
    "string", "integer", "numeric",
    "email", "datetime", "boolean"
}


def is_missing(value):
    """Identify NULL, empty and whitespace-only values."""

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip() == ""

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def matches_type(value, expected_type):
    """Check whether a value matches its configured data type."""

    if expected_type == "string":
        return isinstance(value, str)

    if expected_type == "email":
        return (
            isinstance(value, str)
            and EMAIL_PATTERN.fullmatch(value.strip()) is not None
        )

    if expected_type == "integer":
        if isinstance(value, bool):
            return False

        if isinstance(value, Integral):
            return True

        return (
            isinstance(value, Real)
            and math.isfinite(float(value))
            and float(value).is_integer()
        )

    if expected_type == "numeric":
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    if expected_type == "boolean":
        return (
            isinstance(value, bool)
            or (
                isinstance(value, str)
                and value.strip().lower()
                in {"true", "false", "yes", "no", "1", "0"}
            )
        )

    if expected_type == "datetime":
        if isinstance(value, (int, float, bool)):
            return False

        try:
            pd.to_datetime(value, errors="raise")
            return True
        except (ValueError, TypeError, OverflowError):
            return False

    return False


def validate_dataset(dataframe: pd.DataFrame, rules: dict) -> dict:
    """
    Validate a dataset against configurable rules.

    Returns valid/invalid record counts and row-level errors.
    Original data is never modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not isinstance(rules, dict):
        raise TypeError("Rules must be a dictionary.")

    if not dataframe.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    required = rules.get("required_columns", [])
    column_rules = rules.get("columns", {})

    if not isinstance(required, list) or not all(
        isinstance(column, str) for column in required
    ):
        raise ValueError("required_columns must be a list of strings.")

    if not isinstance(column_rules, dict):
        raise ValueError("columns must be a dictionary.")

    # Validate the configuration before processing records.
    for column, rule in column_rules.items():

        if not isinstance(rule, dict):
            raise ValueError(
                f"Rules for '{column}' must be a dictionary."
            )

        expected = rule.get("type")

        if expected is not None and expected not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported type: {expected}")

        if ("min" in rule or "max" in rule) and expected not in {
            None, "integer", "numeric"
        }:
            raise ValueError(
                f"min/max rules require a numeric type for '{column}'."
            )

        if "allowed_values" in rule and not isinstance(
            rule["allowed_values"], list
        ):
            raise ValueError(
                f"allowed_values for '{column}' must be a list."
            )

        if "pattern" in rule:
            try:
                re.compile(rule["pattern"])
            except (TypeError, re.error) as exc:
                raise ValueError(
                    f"Invalid pattern for '{column}'."
                ) from exc

    configured_columns = list(
        dict.fromkeys(required + list(column_rules))
    )

    schema_errors = [
        f"Required column '{column}' is missing."
        for column in configured_columns
        if column not in dataframe.columns
    ]

    row_errors = []
    valid_mask = []

    column_invalid_counts = {
        column: 0 for column in dataframe.columns
    }

    for position in range(len(dataframe)):

        row = dataframe.iloc[position]
        errors = []

        # Check all required columns, even those without additional rules.
        for column in required:
            if column in dataframe.columns and is_missing(row[column]):
                errors.append({
                    "column": column,
                    "rule": "required",
                    "message": "Value is missing."
                })

        for column, rule in column_rules.items():

            if column not in dataframe.columns:
                continue

            value = row[column]
            missing = is_missing(value)

            if missing:
                if (
                    column not in required
                    and not rule.get("nullable", True)
                ):
                    errors.append({
                        "column": column,
                        "rule": "required",
                        "message": "Value is missing."
                    })
                continue

            expected = rule.get("type")
            type_valid = True

            if expected and not matches_type(value, expected):
                type_valid = False
                errors.append({
                    "column": column,
                    "rule": "type",
                    "message": f"Expected {expected}."
                })

            if type_valid and (
                "min" in rule or "max" in rule
            ):
                numeric_value = (
                    isinstance(value, Real)
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                )

                if not numeric_value:
                    errors.append({
                        "column": column,
                        "rule": "type",
                        "message": "Expected a finite numeric value."
                    })

                else:
                    if "min" in rule and value < rule["min"]:
                        errors.append({
                            "column": column,
                            "rule": "min",
                            "message": (
                                f"Value must be at least {rule['min']}."
                            )
                        })

                    if "max" in rule and value > rule["max"]:
                        errors.append({
                            "column": column,
                            "rule": "max",
                            "message": (
                                f"Value must not exceed {rule['max']}."
                            )
                        })

            if (
                "allowed_values" in rule
                and value not in rule["allowed_values"]
            ):
                errors.append({
                    "column": column,
                    "rule": "allowed_values",
                    "message": "Value is not in the allowed list."
                })

            if "pattern" in rule:
                if not isinstance(value, str) or re.fullmatch(
                    rule["pattern"], value
                ) is None:
                    errors.append({
                        "column": column,
                        "rule": "pattern",
                        "message": "Value does not match the required pattern."
                    })

        valid = len(errors) == 0 and len(schema_errors) == 0
        valid_mask.append(valid)

        for error in errors:
            column_invalid_counts[error["column"]] += 1

        if errors:
            row_errors.append({
                "row_position": position,
                "row_index": str(dataframe.index[position]),
                "errors": errors
            })

    valid_count = sum(valid_mask)

    return {
        "row_count": len(dataframe),
        "valid_row_count": valid_count,
        "invalid_row_count": len(dataframe) - valid_count,
        "schema_errors": schema_errors,
        "row_errors": row_errors,
        "valid_mask": valid_mask,
        "column_summary": [
            {
                "column_name": column,
                "invalid_count": count
            }
            for column, count in column_invalid_counts.items()
        ]
    }

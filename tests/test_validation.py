import pandas as pd
import pytest

from datapulse.validation import validate_dataset


def test_validates_correct_dataset():
    df = pd.DataFrame({
        "order_id": [1, 2],
        "email": ["a@example.com", "b@example.com"],
        "amount": [100, 200],
    })

    rules = {
        "required_columns": ["order_id", "email"],
        "columns": {
            "order_id": {
                "type": "integer",
                "nullable": False,
                "min": 1
            },
            "email": {
                "type": "email",
                "nullable": False
            },
            "amount": {
                "type": "numeric",
                "min": 0
            },
        }
    }

    result = validate_dataset(df, rules)

    assert result["valid_row_count"] == 2
    assert result["invalid_row_count"] == 0


def test_identifies_invalid_email_and_negative_amount():
    df = pd.DataFrame({
        "email": ["invalid-email"],
        "amount": [-50],
    })

    rules = {
        "columns": {
            "email": {"type": "email"},
            "amount": {"type": "numeric", "min": 0},
        }
    }

    result = validate_dataset(df, rules)

    assert result["invalid_row_count"] == 1
    assert len(result["row_errors"][0]["errors"]) == 2


def test_identifies_missing_required_values():
    df = pd.DataFrame({
        "customer": ["Rahul", None]
    })

    result = validate_dataset(
        df,
        {"required_columns": ["customer"]}
    )

    assert result["invalid_row_count"] == 1


def test_identifies_missing_required_column():
    df = pd.DataFrame({
        "amount": [100, 200]
    })

    result = validate_dataset(
        df,
        {"required_columns": ["customer"]}
    )

    assert result["schema_errors"]
    assert result["invalid_row_count"] == 2


def test_validates_allowed_values():
    df = pd.DataFrame({
        "status": ["paid", "unknown"]
    })

    rules = {
        "columns": {
            "status": {
                "allowed_values": ["paid", "pending"]
            }
        }
    }

    result = validate_dataset(df, rules)

    assert result["invalid_row_count"] == 1


def test_rejects_invalid_input():
    with pytest.raises(TypeError):
        validate_dataset([1, 2, 3], {})
import pandas as pd
import pytest

from datapulse.deduplication import (
    find_exact_duplicates,
    detect_near_duplicates,
)


def test_finds_exact_duplicate_rows():
    df = pd.DataFrame({
        "id": [1, 2, 1],
        "name": ["Rahul", "Priya", "Rahul"],
    })

    result = find_exact_duplicates(df)

    assert result["row_count"] == 3
    assert result["unique_row_count"] == 2
    assert result["duplicate_count"] == 1
    assert len(result["duplicate_records"]) == 1
    assert len(result["unique_records"]) == 2


def test_finds_duplicates_using_selected_columns():
    df = pd.DataFrame({
        "order_id": [1, 1, 2],
        "status": ["paid", "pending", "paid"],
    })

    result = find_exact_duplicates(df, subset=["order_id"])

    assert result["duplicate_count"] == 1


def test_handles_dataset_without_duplicates():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Rahul", "Priya", "Amit"],
    })

    result = find_exact_duplicates(df)

    assert result["duplicate_count"] == 0
    assert result["unique_row_count"] == 3


def test_rejects_invalid_subset_column():
    df = pd.DataFrame({"id": [1, 2]})

    with pytest.raises(ValueError):
        find_exact_duplicates(df, subset=["unknown"])


def test_detects_near_duplicate_text():
    df = pd.DataFrame({
        "customer": [
            "Rahul",
            "Rahull",
            "Priya",
            None,
        ]
    })

    result = detect_near_duplicates(
        df,
        column="customer",
        threshold=85,
    )

    assert result["candidate_count"] == 3
    assert result["near_duplicate_count"] >= 1

    match = result["matches"][0]

    assert match["similarity"] >= 85
    assert match["first_value"] == "Rahul"
    assert match["second_value"] == "Rahull"


def test_rejects_invalid_similarity_threshold():
    df = pd.DataFrame({"name": ["Rahul", "Rahull"]})

    with pytest.raises(ValueError):
        detect_near_duplicates(
            df,
            column="name",
            threshold=120,
        )


def test_protects_against_too_many_comparisons():
    df = pd.DataFrame({
        "name": ["Rahul", "Rahull", "Priya", "Amit"]
    })

    with pytest.raises(ValueError):
        detect_near_duplicates(
            df,
            column="name",
            max_comparisons=3,
        )
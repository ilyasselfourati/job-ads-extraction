from pathlib import Path

import pandas as pd
import pytest

from jobscope.dataset import (
    load_labeled_postings,
    merge_rare_classes,
    split_train_test,
    validate_labels,
)


def test_validate_labels_accepts_schema_values_and_missing_values() -> None:
    df = pd.DataFrame(
        {"seniority": ["junior", "lead"], "home_office_policy": ["hybrid", None]}
    )

    validate_labels(df)  # ne leve rien


def test_validate_labels_rejects_a_typo_and_names_the_row() -> None:
    df = pd.DataFrame({"seniority": ["junior", "confirmé"]})

    with pytest.raises(ValueError, match=r"ligne 1, seniority='confirmé'"):
        validate_labels(df)


def test_load_labeled_postings_requires_the_text_columns(tmp_path: Path) -> None:
    path = tmp_path / "annotated.csv"
    pd.DataFrame({"intitule": ["dev"], "seniority": ["junior"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="description"):
        load_labeled_postings(path)


def test_merge_rare_classes_folds_singletons_into_the_majority_without_mutating_input() -> None:
    values = pd.Series(["confirme", "confirme", "senior", "senior", "manager"])

    merged = merge_rare_classes(values)

    assert list(merged) == ["confirme", "confirme", "senior", "senior", "confirme"]
    assert values.iloc[-1] == "manager"


def make_postings(n_per_group: int = 5) -> pd.DataFrame:
    groups = [("confirme", "on_site"), ("confirme", "hybrid"), ("senior", "on_site")]
    rows: list[dict[str, str | None]] = [
        {"intitule": "dev", "description": "texte", "seniority": s, "home_office_policy": h}
        for s, h in groups
        for _ in range(n_per_group)
    ]
    rows.append({"intitule": "chef", "description": "texte", "seniority": "manager", "home_office_policy": None})
    return pd.DataFrame(rows)


def test_split_train_test_keeps_every_row_once_and_both_fields_in_test() -> None:
    df = make_postings()

    train, test = split_train_test(df)

    assert len(train) + len(test) == len(df)
    assert set(train.index).isdisjoint(test.index)
    assert {"on_site", "hybrid"} <= set(test["home_office_policy"])
    assert "manager" not in set(train["seniority"]) | set(test["seniority"])


def test_split_train_test_is_deterministic() -> None:
    df = make_postings()

    first_train, _ = split_train_test(df)
    second_train, _ = split_train_test(df)

    assert list(first_train.index) == list(second_train.index)

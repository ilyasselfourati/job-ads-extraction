from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from jobscope.training import (
    SavedModel,
    load_model,
    save_model,
    train_classifier,
    train_dummy_classifier,
)


def test_train_classifier_returns_a_fitted_pipeline_with_params_from_the_grid(
    texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    model = train_classifier(texts, seniority, small_grid)

    assert isinstance(model.pipeline, Pipeline)
    assert list(model.pipeline.classes_) == ["junior", "senior"]
    assert model.params["clf__C"] in small_grid["clf__C"]
    assert 0.0 <= model.cv_mean <= 1.0


def test_train_classifier_applies_the_selected_vocabulary_size(
    texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    model = train_classifier(texts, seniority, {**small_grid, "features__description__max_features": [3]})

    description = model.pipeline.named_steps["features"].named_transformers_["description"]
    assert len(description.vocabulary_) == 3


def test_train_dummy_classifier_always_predicts_the_majority_class() -> None:
    X = pd.DataFrame({"intitule": ["a"] * 4, "description": ["b"] * 4})
    dummy = train_dummy_classifier(X, pd.Series(["confirme", "confirme", "confirme", "lead"]))

    assert set(dummy.predict(X)) == {"confirme"}


def test_save_and_load_model_round_trip_keeps_metadata(
    tmp_path: Path, texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    model = train_classifier(texts, seniority, small_grid)
    path = tmp_path / "models" / "seniority.joblib"

    save_model(model, "seniority", path)
    loaded = load_model(path)

    # Le modele recharge predit directement sur des textes bruts : les TF-IDF sont dedans.
    assert list(loaded.pipeline.predict(texts)) == list(seniority)
    assert loaded.target == "seniority"
    assert loaded.params == model.params


def test_load_model_refuses_a_model_from_another_sklearn_version(
    tmp_path: Path, texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    model = train_classifier(texts, seniority, small_grid)
    path = tmp_path / "old.joblib"
    joblib.dump(SavedModel(model.pipeline, "seniority", model.params, "0.0.1"), path)

    with pytest.raises(RuntimeError, match="0.0.1"):
        load_model(path)

from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from jobscope.training import (
    Hyperparameters,
    evaluate,
    get_best_hyperparameters,
    load_model,
    save_model,
    search_hyperparameters,
    train_classifier,
    train_dummy_classifier,
)

# 5 exemples par classe (minimum pour StratifiedKFold(n_splits=5)), classes faciles a separer.
# Textes bruts : le Pipeline fait lui-meme le TF-IDF. Mots repetes pour respecter min_df=2.
FIXTURE_X = pd.DataFrame(
    {
        "intitule": ["developpeur python"] * 5 + ["chef marketing"] * 5,
        "description": [
            "python code api",
            "python code data",
            "python api data",
            "python code tests",
            "python data tests",
            "marketing vente plan",
            "marketing vente marque",
            "marketing plan marque",
            "marketing vente pub",
            "marketing plan pub",
        ],
    }
)
FIXTURE_Y = pd.Series(["dev"] * 5 + ["marketing"] * 5)


def test_search_hyperparameters_returns_one_entry_per_combination() -> None:
    results = search_hyperparameters(FIXTURE_X, FIXTURE_Y, None, [0.1, 1.0], [None, "balanced"])

    assert set(results.keys()) == {(0.1, None), (0.1, "balanced"), (1.0, None), (1.0, "balanced")}


def test_get_best_hyperparameters_picks_smallest_c_among_tied_candidates() -> None:
    # C=10 a le meilleur score brut, mais C=1 reste au-dessus du seuil (0.85 - 0.10 = 0.75).
    cv_results: dict[Hyperparameters, tuple[float, float]] = {
        (0.01, None): (0.30, 0.05),
        (1.0, None): (0.80, 0.05),
        (10.0, None): (0.85, 0.10),
    }

    assert get_best_hyperparameters(cv_results) == (1.0, None)


def test_get_best_hyperparameters_prefers_higher_score_when_c_is_equal() -> None:
    cv_results: dict[Hyperparameters, tuple[float, float]] = {
        (1.0, None): (0.70, 0.05),
        (1.0, "balanced"): (0.72, 0.05),
    }

    assert get_best_hyperparameters(cv_results) == (1.0, "balanced")


def test_train_classifier_returns_fitted_pipeline_with_a_candidate_c() -> None:
    model = train_classifier(FIXTURE_X, FIXTURE_Y, 3, [0.1, 1.0], [None, "balanced"])

    assert isinstance(model, Pipeline)
    assert model.named_steps["clf"].C in (0.1, 1.0)
    assert list(model.classes_) == ["dev", "marketing"]


def test_train_classifier_uses_the_given_description_vocabulary_size() -> None:
    model = train_classifier(FIXTURE_X, FIXTURE_Y, 3, [1.0], [None])

    description_vectorizer = model.named_steps["features"].named_transformers_["description"]
    assert len(description_vectorizer.vocabulary_) == 3


def test_evaluate_shows_why_accuracy_misleads_on_imbalanced_classes() -> None:
    # Le dummy predit toujours "confirme" : 3/4 de bonnes reponses (75 % d'accuracy),
    # mais il rate 100 % des "lead" -> F1 lead = 0 et le macro F1 s'effondre.
    X_train = pd.DataFrame({"f": [0.0] * 4})
    y_train = pd.Series(["confirme", "confirme", "confirme", "lead"])
    dummy = train_dummy_classifier(X_train, y_train)

    result = evaluate(dummy, X_train, y_train)

    assert result.per_class_f1["lead"] == 0.0
    assert result.per_class_f1["confirme"] == pytest.approx(6 / 7)  # P=3/4, R=1
    assert result.macro_f1 == pytest.approx(3 / 7)  # moyenne de 6/7 et 0


def test_evaluate_gives_perfect_scores_on_perfect_predictions() -> None:
    model = train_classifier(FIXTURE_X, FIXTURE_Y, None, [1.0], [None])

    result = evaluate(model, FIXTURE_X, FIXTURE_Y)

    assert result.macro_f1 == 1.0
    assert set(result.per_class_f1.keys()) == {"dev", "marketing"}


def test_save_and_load_model_round_trip(tmp_path: Path) -> None:
    model = train_classifier(FIXTURE_X, FIXTURE_Y, None, [1.0], [None])
    path = tmp_path / "models" / "seniority.joblib"

    save_model(model, path)
    loaded = load_model(path)

    # Le modele recharge predit directement sur des textes bruts : les TF-IDF sont dedans.
    assert list(loaded.predict(FIXTURE_X)) == list(FIXTURE_Y)

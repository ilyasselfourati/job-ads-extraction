from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from jobscope.training import (
    Hyperparameters,
    ModelArtifacts,
    evaluate,
    get_best_hyperparameters,
    load_artifacts,
    save_artifacts,
    search_hyperparameters,
    train_classifier,
    train_dummy_classifier,
)

# 5 exemples par classe (minimum pour StratifiedKFold(n_splits=5)), classes faciles a separer.
FIXTURE_X = pd.DataFrame(
    {
        "python": [1.0, 0.9, 0.8, 1.0, 0.7, 0.0, 0.1, 0.0, 0.2, 0.0],
        "marketing": [0.0, 0.1, 0.0, 0.2, 0.0, 1.0, 0.9, 0.8, 1.0, 0.7],
    }
)
FIXTURE_Y = pd.Series(["dev"] * 5 + ["marketing"] * 5)


def test_search_hyperparameters_returns_one_entry_per_combination() -> None:
    results = search_hyperparameters(FIXTURE_X, FIXTURE_Y, [0.1, 1.0], [None, "balanced"])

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


def test_train_classifier_returns_fitted_model_with_a_candidate_c() -> None:
    model = train_classifier(FIXTURE_X, FIXTURE_Y, [0.1, 1.0], [None, "balanced"])

    assert isinstance(model, LogisticRegression)
    assert model.C in (0.1, 1.0)
    assert list(model.classes_) == ["dev", "marketing"]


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
    model = train_classifier(FIXTURE_X, FIXTURE_Y, [1.0], [None])

    result = evaluate(model, FIXTURE_X, FIXTURE_Y)

    assert result.macro_f1 == 1.0
    assert set(result.per_class_f1.keys()) == {"dev", "marketing"}


def test_save_and_load_artifacts_round_trip(tmp_path: Path) -> None:
    texts = pd.Series(["python dev", "python data", "marketing plan", "marketing ads"])
    artifacts = ModelArtifacts(
        intitule_vectorizer=TfidfVectorizer().fit(texts),
        description_vectorizer=TfidfVectorizer().fit(texts),
        classifier=train_classifier(FIXTURE_X, FIXTURE_Y, [1.0], [None]),
    )
    path = tmp_path / "models" / "seniority.joblib"

    save_artifacts(artifacts, path)
    loaded = load_artifacts(path)

    assert list(loaded.classifier.predict(FIXTURE_X)) == list(FIXTURE_Y)
    assert loaded.intitule_vectorizer.vocabulary_ == artifacts.intitule_vectorizer.vocabulary_

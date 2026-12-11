"""Entrainement et sauvegarde des classifieurs de la baseline classique (approche A).

Le modele est un Pipeline (TF-IDF intitule + description -> LogisticRegression) : il prend
les textes bruts en entree, et chaque .fit() reentraine aussi les TF-IDF.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from jobscope.dataset import RANDOM_STATE
from jobscope.features import build_text_features
from jobscope.model_selection import select_simplest_within_one_std

# Toutes les combinaisons sont essayees ensemble (6 x 10 x 2 = 120), chacune en validation croisee.
# Petit C = modele plus prudent (plus regularise). None = vocabulaire complet de la description.
PARAM_GRID: dict[str, list[Any]] = {
    "features__description__max_features": [50, 100, 150, 200, 300, None],
    "clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0],
    "clf__class_weight": [None, "balanced"],
}
CV_FOLDS = 5


def build_pipeline() -> Pipeline:
    """TF-IDF (intitule + description) puis LogisticRegression, dans un seul objet."""
    return Pipeline(
        [
            ("features", build_text_features()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


@dataclass
class TrainedModel:
    pipeline: Pipeline
    params: dict[str, Any]
    cv_mean: float
    cv_std: float


def train_classifier(
    X: pd.DataFrame, y: pd.Series, param_grid: dict[str, list[Any]] = PARAM_GRID
) -> TrainedModel:
    """Cherche les hyperparametres par validation croisee, puis reentraine sur tout le train.

    C'est le Pipeline entier qui est valide : a chaque pli, les TF-IDF n'apprennent que sur
    les offres d'entrainement du pli. Le choix final suit la regle du "1 ecart-type".
    """
    search = GridSearchCV(
        build_pipeline(),
        param_grid,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        refit=select_simplest_within_one_std,
        error_score="raise",
    )
    search.fit(X, y)
    best = search.best_index_
    return TrainedModel(
        pipeline=search.best_estimator_,
        params=search.cv_results_["params"][best],
        cv_mean=float(search.cv_results_["mean_test_score"][best]),
        cv_std=float(search.cv_results_["std_test_score"][best]),
    )


def train_dummy_classifier(X: pd.DataFrame, y: pd.Series) -> DummyClassifier:
    """Plancher de comparaison : predit toujours la classe la plus frequente du train."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X, y)
    return dummy


@dataclass
class SavedModel:
    """Ce qui est ecrit sur disque : le Pipeline, plus de quoi savoir d'ou il vient."""

    pipeline: Pipeline
    target: str
    params: dict[str, Any]
    sklearn_version: str


def save_model(model: TrainedModel, target: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(SavedModel(model.pipeline, target, model.params, sklearn.__version__), path)


def load_model(path: Path) -> SavedModel:
    """Recharge un modele, en refusant un fichier cree par une autre version de scikit-learn.

    joblib stocke les objets Python tels quels : rien ne garantit qu'ils se comportent pareil
    avec une autre version de la librairie. Mieux vaut une erreur claire qu'une prediction fausse.
    """
    saved = joblib.load(path)
    if not isinstance(saved, SavedModel):
        raise TypeError(f"{path} ne contient pas un SavedModel : reentrainer avec jobscope.train_baseline")
    if saved.sklearn_version != sklearn.__version__:
        raise RuntimeError(
            f"{path} a ete cree avec scikit-learn {saved.sklearn_version}, "
            f"version installee {sklearn.__version__} : reentrainer le modele"
        )
    return saved

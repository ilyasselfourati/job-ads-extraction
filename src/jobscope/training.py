"""Entrainement, evaluation et sauvegarde des classifieurs de la baseline v1.1.

Le modele est un Pipeline (TF-IDF intitule + description -> LogisticRegression) : il prend
les textes bruts en entree, et chaque .fit() reentraine aussi les TF-IDF.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from jobscope.features import build_text_features
from jobscope.model_selection import pick_simplest_within_one_std

# Petit C = modele plus prudent (plus regularise). On balaie plusieurs ordres de grandeur.
# v1.1 s'arretait a 0.01, et home_office_policy l'avait choisi : on ne savait pas si un C
# encore plus petit aurait ete meilleur. La grille descend donc a 0.001, avec des pas intermediaires.
C_CANDIDATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
CLASS_WEIGHT_CANDIDATES: list[str | None] = [None, "balanced"]

Hyperparameters = tuple[float, str | None]  # (C, class_weight)


def build_pipeline(
    description_max_features: int | None, c: float, class_weight: str | None
) -> Pipeline:
    """TF-IDF (intitule + description) puis LogisticRegression, dans un seul objet."""
    return Pipeline(
        [
            ("features", build_text_features(description_max_features)),
            ("clf", LogisticRegression(C=c, class_weight=class_weight, max_iter=1000)),
        ]
    )


def search_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    description_max_features: int | None,
    c_candidates: list[float] = C_CANDIDATES,
    class_weight_candidates: list[str | None] = CLASS_WEIGHT_CANDIDATES,
) -> dict[Hyperparameters, tuple[float, float]]:
    """Score macro F1 (moyenne, ecart-type) en validation croisee pour chaque combinaison.

    `X` contient les textes bruts (colonnes intitule et description). C'est le Pipeline entier
    qui est valide : a chaque pli, les TF-IDF n'apprennent que sur les offres d'entrainement du pli.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results: dict[Hyperparameters, tuple[float, float]] = {}

    for c in c_candidates:
        for class_weight in class_weight_candidates:
            model = build_pipeline(description_max_features, c, class_weight)
            scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
            cv_results[(c, class_weight)] = (float(scores.mean()), float(scores.std()))
    return cv_results


def get_best_hyperparameters(
    cv_results: dict[Hyperparameters, tuple[float, float]],
) -> Hyperparameters:
    """Meme regle que pour max_features : le plus petit C parmi les ex aequo statistiques."""
    return pick_simplest_within_one_std(cv_results, complexity=lambda params: params[0])


def train_classifier(
    X: pd.DataFrame,
    y: pd.Series,
    description_max_features: int | None,
    c_candidates: list[float] = C_CANDIDATES,
    class_weight_candidates: list[str | None] = CLASS_WEIGHT_CANDIDATES,
) -> Pipeline:
    """Choisit C et class_weight par validation croisee, puis reentraine tout le Pipeline sur le train."""
    cv_results = search_hyperparameters(
        X, y, description_max_features, c_candidates, class_weight_candidates
    )
    best_c, best_class_weight = get_best_hyperparameters(cv_results)

    model = build_pipeline(description_max_features, best_c, best_class_weight)
    model.fit(X, y)
    return model


def train_dummy_classifier(X: pd.DataFrame, y: pd.Series) -> DummyClassifier:
    """Plancher de comparaison : predit toujours la classe la plus frequente du train."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X, y)
    return dummy


@dataclass
class EvaluationResult:
    macro_f1: float
    per_class_f1: dict[str, float]


def evaluate(
    model: Pipeline | DummyClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> EvaluationResult:
    """Macro F1 + F1 par classe sur le jeu de test.

    Une classe jamais predite (ex. 'lead' pour le dummy) obtient un F1 de 0 au lieu d'un warning.
    """
    y_pred = model.predict(X_test)
    labels = sorted(set(y_test) | set(y_pred))

    per_class = f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
    macro = f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)
    return EvaluationResult(
        macro_f1=float(macro),
        per_class_f1={label: float(score) for label, score in zip(labels, per_class)},
    )


def save_model(model: Pipeline, path: Path) -> None:
    """Le Pipeline contient deja les TF-IDF entraines : un seul objet a sauvegarder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Pipeline:
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"{path} ne contient pas un Pipeline sklearn")
    return model

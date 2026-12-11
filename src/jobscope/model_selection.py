"""Regle de selection d'hyperparametres partagee par toute la baseline."""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

Candidate = TypeVar("Candidate")


def pick_simplest_within_one_std(
    cv_results: Mapping[Candidate, tuple[float, float]],
    complexity: Callable[[Candidate], tuple[float, ...]],
) -> Candidate:
    """Regle du "1 ecart-type" : parmi les candidats dont le score moyen est au moins
    (meilleur score moyen - son ecart-type), garde le plus simple.

    `cv_results` associe chaque candidat a (score moyen, ecart-type) de validation croisee.
    `complexity` dit a quel point un candidat est complexe, sous forme de tuple compare dans
    l'ordre (plus petit = plus simple). A complexite egale, le meilleur score moyen l'emporte.
    """
    best_mean, best_std = max(cv_results.values(), key=lambda mean_std: mean_std[0])
    threshold = best_mean - best_std

    eligible = [
        (candidate, mean) for candidate, (mean, _) in cv_results.items() if mean >= threshold
    ]
    simplest, _ = min(eligible, key=lambda item: (complexity(item[0]), -item[1]))
    return simplest


def pipeline_complexity(params: Mapping[str, Any]) -> tuple[float, ...]:
    """Complexite d'un jeu d'hyperparametres du Pipeline baseline.

    D'abord C (plus petit = plus regularise = plus prudent), puis la taille du vocabulaire de
    la description (None = vocabulaire complet = le plus complexe).
    """
    max_features = params["features__description__max_features"]
    return (params["clf__C"], math.inf if max_features is None else max_features)


def select_simplest_within_one_std(cv_results: Mapping[str, Sequence[Any]]) -> int:
    """Version de la regle pour GridSearchCV(refit=...) : recoit cv_results_, renvoie un index."""
    scores = {
        index: (float(mean), float(std))
        for index, (mean, std) in enumerate(
            zip(cv_results["mean_test_score"], cv_results["std_test_score"], strict=True)
        )
    }
    return pick_simplest_within_one_std(
        scores, complexity=lambda index: pipeline_complexity(cv_results["params"][index])
    )

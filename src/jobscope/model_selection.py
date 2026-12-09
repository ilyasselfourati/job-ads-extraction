"""Regle de selection d'hyperparametres partagee par toute la baseline."""

from collections.abc import Callable, Mapping
from typing import TypeVar

Candidate = TypeVar("Candidate")


def pick_simplest_within_one_std(
    cv_results: Mapping[Candidate, tuple[float, float]],
    complexity: Callable[[Candidate], float],
) -> Candidate:
    """Regle du "1 ecart-type" : parmi les candidats dont le score moyen est au moins
    (meilleur score moyen - son ecart-type), garde le plus simple.

    `cv_results` associe chaque candidat a (score moyen, ecart-type) de validation croisee.
    `complexity` dit a quel point un candidat est complexe (plus petit = plus simple).
    A complexite egale, le meilleur score moyen l'emporte.
    """
    best_mean, best_std = max(cv_results.values(), key=lambda mean_std: mean_std[0])
    threshold = best_mean - best_std

    eligible = [
        (candidate, mean) for candidate, (mean, _) in cv_results.items() if mean >= threshold
    ]
    simplest, _ = min(eligible, key=lambda item: (complexity(item[0]), -item[1]))
    return simplest

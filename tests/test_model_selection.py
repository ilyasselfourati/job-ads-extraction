from typing import Any

from jobscope.model_selection import (
    pick_simplest_within_one_std,
    pipeline_complexity,
    select_simplest_within_one_std,
)


def by_value(candidate: float) -> tuple[float, ...]:
    return (candidate,)


def test_pick_returns_clear_winner_when_others_are_far_below() -> None:
    cv_results = {50.0: (0.5, 0.01), 100.0: (0.9, 0.01), 300.0: (0.6, 0.01)}

    assert pick_simplest_within_one_std(cv_results, by_value) == 100.0


def test_pick_keeps_the_simplest_among_statistically_tied_candidates() -> None:
    # Meilleur score brut : 300 (0.85). Seuil 0.85 - 0.10 = 0.75 : 50 et 100 sont eligibles.
    cv_results = {50.0: (0.80, 0.05), 100.0: (0.82, 0.05), 300.0: (0.85, 0.10)}

    assert pick_simplest_within_one_std(cv_results, by_value) == 50.0


def test_pick_prefers_the_higher_score_when_complexity_is_equal() -> None:
    cv_results = {"a": (0.70, 0.05), "b": (0.72, 0.05)}

    assert pick_simplest_within_one_std(cv_results, lambda _: (1.0,)) == "b"


def params(c: float, max_features: int | None, class_weight: str | None = None) -> dict[str, Any]:
    return {
        "clf__C": c,
        "features__description__max_features": max_features,
        "clf__class_weight": class_weight,
    }


def test_pipeline_complexity_orders_by_c_then_vocabulary_size_with_none_last() -> None:
    assert pipeline_complexity(params(0.1, 300)) < pipeline_complexity(params(1.0, 50))
    assert pipeline_complexity(params(1.0, 50)) < pipeline_complexity(params(1.0, None))


def test_select_simplest_within_one_std_returns_an_index_into_cv_results() -> None:
    # Index 2 a le meilleur score, mais l'index 1 (C plus petit) reste au-dessus du seuil.
    cv_results: dict[str, list[Any]] = {
        "params": [params(0.01, 50), params(0.1, 50), params(10.0, 50)],
        "mean_test_score": [0.30, 0.80, 0.85],
        "std_test_score": [0.05, 0.05, 0.10],
    }

    assert select_simplest_within_one_std(cv_results) == 1

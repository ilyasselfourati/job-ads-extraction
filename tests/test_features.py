import pandas as pd
import pytest

from jobscope.features import (
    apply_cv_search_and_get_results,
    build_text_features,
    drop_rows_with_missing_values_on_target_series,
    get_best_max_features,
)

# 5 exemples par classe pour satisfaire StratifiedKFold(n_splits=5), avec des mots
# repetes (min_df=2) pour que TfidfVectorizer ne se retrouve pas avec un vocabulaire vide.
FIXTURE_X = pd.Series(
    [
        "python developer java",
        "python developer sql",
        "python manager node",
        "python intern css",
        "python lead ruby",
        "marketing sales growth",
        "marketing sales plan",
        "marketing lead ads",
        "marketing growth hack",
        "marketing plan brand",
    ]
)
FIXTURE_Y = pd.Series(["a", "a", "a", "a", "a", "b", "b", "b", "b", "b"])


def test_apply_cv_search_and_get_results_returns_one_entry_per_candidate() -> None:
    candidates = [1, 2, None]

    results = apply_cv_search_and_get_results(FIXTURE_X, FIXTURE_Y, candidates)

    assert set(results.keys()) == set(candidates)


def test_apply_cv_search_and_get_results_values_are_mean_std_float_pairs() -> None:
    results = apply_cv_search_and_get_results(FIXTURE_X, FIXTURE_Y, [1, 2])

    for value in results.values():
        assert isinstance(value, tuple)
        assert len(value) == 2
        mean, std = value
        assert isinstance(mean, float)
        assert isinstance(std, float)


def test_apply_cv_search_and_get_results_raises_on_nan_target() -> None:
    y_with_nan = FIXTURE_Y.copy()
    y_with_nan.iloc[0] = None

    with pytest.raises(ValueError):
        apply_cv_search_and_get_results(FIXTURE_X, y_with_nan, [1, 2])


def test_get_best_max_features_returns_clear_winner_when_others_are_far_below() -> None:
    cv_results = {50: (0.5, 0.01), 100: (0.9, 0.01), None: (0.6, 0.01)}

    assert get_best_max_features(cv_results) == 100


def test_get_best_max_features_picks_smallest_among_statistically_tied_candidates() -> None:
    # Le meilleur score brut est 300 (0.85), mais son seuil (0.85 - 0.10 = 0.75) est
    # aussi depasse par 50 et 100 : la regle du 1-std doit retenir le plus simple, 50.
    cv_results: dict[int | None, tuple[float, float]] = {50: (0.80, 0.05), 100: (0.82, 0.05), 300: (0.85, 0.10)}

    assert get_best_max_features(cv_results) == 50


def test_get_best_max_features_prefers_smaller_int_over_none_when_both_eligible() -> None:
    # None (0.82) est le meilleur score brut, mais 50 reste eligible (seuil = 0.77).
    # None ne doit jamais etre prefere a un entier eligible plus simple.
    cv_results = {50: (0.80, 0.05), None: (0.82, 0.05)}

    assert get_best_max_features(cv_results) == 50


def test_get_best_max_features_returns_none_when_it_is_the_only_eligible_candidate() -> None:
    cv_results = {50: (0.10, 0.01), None: (0.90, 0.01)}

    assert get_best_max_features(cv_results) is None


def test_drop_rows_with_missing_values_on_target_series_keeps_x_and_y_aligned() -> None:
    y = pd.Series(["a", None, "b"])

    X_clean, y_clean = drop_rows_with_missing_values_on_target_series(FIXTURE_X.iloc[:3], y)

    assert list(X_clean.index) == list(y_clean.index) == [0, 2]


TEXT_DF = pd.DataFrame(
    {
        "intitule": ["developer informatique"] * 5 + ["chef marketing"] * 5,
        "description": list(FIXTURE_X),
    }
)


def test_build_text_features_puts_intitule_and_description_side_by_side() -> None:
    features = build_text_features(description_max_features=None).fit(TEXT_DF)

    matrix = features.transform(TEXT_DF)

    intitule_vocabulary = features.named_transformers_["intitule"].vocabulary_
    description_vocabulary = features.named_transformers_["description"].vocabulary_
    assert matrix.shape == (10, len(intitule_vocabulary) + len(description_vocabulary))


def test_build_text_features_limits_only_the_description_vocabulary() -> None:
    features = build_text_features(description_max_features=2).fit(TEXT_DF)

    assert len(features.named_transformers_["description"].vocabulary_) == 2
    assert features.named_transformers_["intitule"].max_features is None


def test_build_text_features_is_not_fitted_until_the_pipeline_fits_it() -> None:
    # C'est ce qui evite la fuite : le vocabulaire n'existe qu'apres .fit(), sur les offres recues.
    features = build_text_features(description_max_features=2)

    assert not hasattr(features, "named_transformers_")

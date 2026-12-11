import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from jobscope.model_selection import pick_simplest_within_one_std

MAX_FEATURES_CANDIDATES = [50, 100, 150, 200, 300, None]

def apply_cv_search_and_get_results(
    X: pd.Series,
    y: pd.Series,
    max_features_candidates: list[int|None] = MAX_FEATURES_CANDIDATES,
) -> dict[int|None, tuple[float,float]]:
    if y.isna().any():
        raise ValueError("Target variable contains NaN values. Please handle missing values before proceeding.")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for max_features in max_features_candidates:
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(min_df=2, max_features=max_features)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1_macro")
        cv_results[max_features] = (scores.mean(), scores.std())
    return cv_results

def get_best_max_features(
    cv_results: dict[int|None, tuple[float,float]]
) -> int|None:
    # None = vocabulaire complet = le candidat le plus complexe.
    return pick_simplest_within_one_std(
        cv_results, complexity=lambda mf: mf if mf is not None else float("inf")
    )


def drop_rows_with_missing_values_on_target_series(
    X: pd.Series, 
    y: pd.Series
) -> tuple[pd.Series, pd.Series]:
    mask = y.notna()
    return X[mask], y[mask]

def build_text_features(description_max_features: int | None) -> ColumnTransformer:
    """Transforme intitule + description en une seule matrice TF-IDF (deux vectorizers cote a cote).

    Pas encore entraine : c'est le Pipeline qui appellera .fit(), sur les seules offres qu'il recoit.
    En validation croisee, le vocabulaire et l'IDF ne voient donc jamais le pli de validation.
    Les noms de colonne sont passes en texte ("intitule"), pas en liste : TfidfVectorizer attend
    une seule colonne de textes, pas un tableau a deux dimensions.
    """
    return ColumnTransformer(
        [
            ("intitule", TfidfVectorizer(min_df=2), "intitule"),
            (
                "description",
                TfidfVectorizer(min_df=2, max_features=description_max_features),
                "description",
            ),
        ]
    )

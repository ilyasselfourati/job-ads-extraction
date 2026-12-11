"""Transformation des textes d'une offre (intitule + description) en features TF-IDF."""

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


def build_text_features(description_max_features: int | None = None) -> ColumnTransformer:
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

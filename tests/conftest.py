from typing import Any

import pandas as pd
import pytest

# 5 offres par classe (minimum pour StratifiedKFold(n_splits=5)), classes faciles a separer.
# Textes bruts : le Pipeline fait lui-meme le TF-IDF. Mots repetes pour respecter min_df=2.


@pytest.fixture
def small_grid() -> dict[str, list[Any]]:
    """Petite grille d'hyperparametres : 8 combinaisons au lieu de 120, pour des tests rapides."""
    return {
        "features__description__max_features": [3, None],
        "clf__C": [0.1, 1.0],
        "clf__class_weight": [None, "balanced"],
    }


@pytest.fixture
def texts() -> pd.DataFrame:
    return pd.DataFrame(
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


@pytest.fixture
def seniority() -> pd.Series:
    return pd.Series(["junior"] * 5 + ["senior"] * 5)

import pandas as pd

from jobscope.features import build_text_features

# Mots repetes pour respecter min_df=2.
TEXT_DF = pd.DataFrame(
    {
        "intitule": ["developer informatique"] * 5 + ["chef marketing"] * 5,
        "description": [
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
        ],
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

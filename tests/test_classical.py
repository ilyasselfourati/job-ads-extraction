from typing import Any

import pandas as pd
import pytest

from jobscope.classical import ClassicalExtractor
from jobscope.extraction import Extractor
from jobscope.schema import Posting, Seniority
from jobscope.training import train_classifier


def test_classical_extractor_returns_one_validated_extraction_per_posting(
    texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    pipeline = train_classifier(texts, seniority, small_grid).pipeline
    extractor: Extractor = ClassicalExtractor({"seniority": pipeline})

    extractions = extractor.extract(
        [
            Posting(intitule="developpeur python", description="python code api"),
            Posting(intitule="chef marketing", description="marketing vente plan"),
        ]
    )

    assert [e.seniority for e in extractions] == [Seniority.JUNIOR, Seniority.SENIOR]
    # Pas de modele pour ce champ : il reste vide plutot que d'inventer une valeur.
    assert all(e.home_office_policy is None for e in extractions)


def test_classical_extractor_rejects_a_field_missing_from_the_schema(
    texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    pipeline = train_classifier(texts, seniority, small_grid).pipeline

    with pytest.raises(ValueError, match="salaire"):
        ClassicalExtractor({"salaire": pipeline})


def test_classical_extractor_handles_an_empty_batch() -> None:
    assert ClassicalExtractor({}).extract([]) == []


def test_classical_extractor_describes_the_chosen_hyperparameters(
    texts: pd.DataFrame, seniority: pd.Series, small_grid: dict[str, list[Any]]
) -> None:
    trained = train_classifier(texts, seniority, small_grid)

    info = ClassicalExtractor({"seniority": trained.pipeline}).run_info()

    assert info.params["seniority.C"] == trained.params["clf__C"]
    assert set(info.params) == {"seniority.C", "seniority.class_weight", "seniority.max_features"}

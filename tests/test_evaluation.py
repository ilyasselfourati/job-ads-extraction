from collections.abc import Sequence

import pandas as pd
import pytest

from jobscope.evaluation import evaluate_extractor, evaluate_predictions
from jobscope.schema import Extraction, Posting


def test_evaluate_predictions_shows_why_accuracy_misleads_on_imbalanced_classes() -> None:
    # Toujours "confirme" : 3/4 de bonnes reponses (75 % d'accuracy),
    # mais 100 % des "lead" rates -> F1 lead = 0 et le macro F1 s'effondre.
    result = evaluate_predictions(["confirme", "confirme", "confirme", "lead"], ["confirme"] * 4)

    assert result.per_class_f1["lead"] == 0.0
    assert result.per_class_f1["confirme"] == pytest.approx(6 / 7)  # P=3/4, R=1
    assert result.macro_f1 == pytest.approx(3 / 7)


def test_evaluate_predictions_counts_a_missing_answer_as_an_error() -> None:
    result = evaluate_predictions(["junior", "senior"], ["junior", None])

    assert set(result.per_class_f1) == {"junior", "senior"}
    assert result.per_class_f1["senior"] == 0.0


class AlwaysHybrid:
    """Un faux Extractor : il suffit d'avoir une methode extract() pour respecter l'interface."""

    def extract(self, postings: Sequence[Posting]) -> list[Extraction]:
        return [Extraction(home_office_policy="hybrid") for _ in postings]  # type: ignore[arg-type]


def test_evaluate_extractor_scores_each_field_and_skips_unlabeled_postings() -> None:
    test = pd.DataFrame(
        {
            "intitule": ["a", "b", "c"],
            "description": ["x", "y", "z"],
            "home_office_policy": ["hybrid", "on_site", None],
            "seniority": ["junior", "junior", "senior"],
        }
    )

    results = evaluate_extractor(AlwaysHybrid(), test, ["home_office_policy", "seniority"])

    assert results["home_office_policy"].per_class_f1 == {"hybrid": pytest.approx(2 / 3), "on_site": 0.0}
    # Pas de prediction de seniority : chaque offre compte comme une erreur.
    assert results["seniority"].macro_f1 == 0.0

"""Approche A : la baseline classique (TF-IDF + LogisticRegression), vue comme un Extractor."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from sklearn.pipeline import Pipeline

from jobscope.dataset import SUPPORTED_TARGETS
from jobscope.extraction import RunInfo, postings_to_frame
from jobscope.schema import Extraction, Posting
from jobscope.training import load_model


class ClassicalExtractor:
    """Un Pipeline par champ. Les champs sans modele restent a None dans l'Extraction."""

    def __init__(self, pipelines: Mapping[str, Pipeline]) -> None:
        unknown = set(pipelines) - set(Extraction.model_fields)
        if unknown:
            raise ValueError(f"Champs inconnus du schema : {sorted(unknown)}")
        self.pipelines = dict(pipelines)

    @classmethod
    def load(cls, models_dir: Path, fields: Sequence[str] = SUPPORTED_TARGETS) -> "ClassicalExtractor":
        """Charge models_dir/<champ>.joblib pour chaque champ."""
        return cls({field: load_model(models_dir / f"{field}.joblib").pipeline for field in fields})

    def run_info(self) -> RunInfo:
        """Les hyperparametres retenus pour chaque champ (ex. seniority.C)."""
        params: dict[str, object] = {}
        for field, pipeline in self.pipelines.items():
            pipeline_params = pipeline.get_params()
            params[f"{field}.C"] = pipeline_params["clf__C"]
            params[f"{field}.class_weight"] = pipeline_params["clf__class_weight"]
            params[f"{field}.max_features"] = pipeline_params["features__description__max_features"]
        return RunInfo(params=params)

    def extract(self, postings: Sequence[Posting]) -> list[Extraction]:
        if not postings:
            return []
        X = postings_to_frame(postings)
        predictions = {field: pipeline.predict(X) for field, pipeline in self.pipelines.items()}
        # Extraction(...) valide chaque valeur contre les enums de schema.py.
        return [
            Extraction(**{field: str(values[i]) for field, values in predictions.items()})  # type: ignore[arg-type]
            for i in range(len(postings))
        ]

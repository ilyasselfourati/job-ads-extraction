"""Suivi des experiences avec MLflow : chaque entrainement et chaque evaluation devient un "run".

Un run garde ce qui a ete lance (parametres), ce que ca a donne (metriques) et des fichiers
(le prompt du LLM, le modele sauvegarde). On peut ensuite comparer les runs dans l'interface :

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Par defaut tout est stocke en local dans `mlflow.db` (+ `mlartifacts/` pour les fichiers).
La variable d'environnement MLFLOW_TRACKING_URI permet d'envoyer les runs ailleurs.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import mlflow

from jobscope.evaluation import EvaluationResult
from jobscope.extraction import RunInfo

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "jobscope"
DEFAULT_ARTIFACT_LOCATION = Path("mlartifacts")


def configure() -> None:
    """Pointe MLflow vers la base locale (sauf si MLFLOW_TRACKING_URI est defini) et l'experience."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(DEFAULT_TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=DEFAULT_ARTIFACT_LOCATION.resolve().as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)


def results_to_metrics(results: Mapping[str, EvaluationResult], prefix: str = "") -> dict[str, float]:
    """{'seniority': EvaluationResult} -> {'seniority_macro_f1': ..., 'seniority_f1_junior': ...}."""
    metrics = {}
    for field, result in results.items():
        metrics[f"{prefix}{field}_macro_f1"] = result.macro_f1
        for label, score in result.per_class_f1.items():
            metrics[f"{prefix}{field}_f1_{label}"] = score
    return metrics


def log_run(
    run_name: str,
    tags: Mapping[str, str],
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    texts: Mapping[str, str] | None = None,
    files: list[Path] | None = None,
) -> str:
    """Enregistre un run complet et renvoie son identifiant."""
    configure()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(dict(tags))
        # MLflow stocke les parametres comme du texte : None devient "None".
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(dict(metrics))
        for filename, text in (texts or {}).items():
            mlflow.log_text(text, filename)
        for path in files or []:
            mlflow.log_artifact(str(path))
        return str(run.info.run_id)


def log_evaluation(
    approach: str, split: str, results: Mapping[str, EvaluationResult], info: RunInfo
) -> str:
    """Un run par evaluation : approche, jeu de donnees, parametres de l'approche, scores."""
    return log_run(
        run_name=f"eval-{approach}-{split}",
        tags={"kind": "evaluation", "approach": approach, "split": split},
        params=info.params,
        metrics={**results_to_metrics(results), **info.metrics},
        texts=info.texts,
    )

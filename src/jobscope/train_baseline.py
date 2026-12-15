"""Entraine, evalue et sauvegarde la baseline classique pour un champ cible.

Usage :
    uv run python -m jobscope.train_baseline --target seniority
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jobscope.dataset import SUPPORTED_TARGETS, TEXT_COLUMNS, load_labeled_postings
from jobscope.evaluation import EvaluationResult, evaluate_predictions
from jobscope.training import save_model, train_classifier, train_dummy_classifier


def print_comparison(model_result: EvaluationResult, dummy_result: EvaluationResult) -> None:
    print(f"{'':<12}{'modele':>10}{'dummy':>10}")
    print(f"{'macro F1':<12}{model_result.macro_f1:>10.3f}{dummy_result.macro_f1:>10.3f}")
    for label, score in model_result.per_class_f1.items():
        dummy_score = dummy_result.per_class_f1.get(label, 0.0)
        print(f"{'  ' + label:<12}{score:>10.3f}{dummy_score:>10.3f}")


@dataclass
class BaselineReport:
    model: EvaluationResult
    dummy: EvaluationResult
    params: dict[str, Any]
    cv_mean: float
    cv_std: float
    model_path: Path


def run_baseline(target: str, data_dir: Path, models_dir: Path) -> BaselineReport:
    """Entraine, evalue et sauvegarde le modele pour `target`.

    Les offres dont `target` est manquant sont ignorees, au train comme au test.
    """
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"Champ non supporte : {target!r} (choix : {SUPPORTED_TARGETS})")
    train = load_labeled_postings(data_dir / "train.csv").dropna(subset=[target])
    test = load_labeled_postings(data_dir / "test.csv").dropna(subset=[target])
    X_train, y_train = train[TEXT_COLUMNS], train[target]
    X_test, y_test = test[TEXT_COLUMNS], test[target]

    # 1. Entrainement : hyperparametres choisis par validation croisee sur le train seulement.
    model = train_classifier(X_train, y_train)
    dummy = train_dummy_classifier(X_train, y_train)
    print(f"[{target}] {model.params} (CV macro F1 {model.cv_mean:.3f} ± {model.cv_std:.3f})")

    # 2. Evaluation sur le test, qu'on touche pour la premiere fois ici.
    path = models_dir / f"{target}.joblib"
    report = BaselineReport(
        model=evaluate_predictions(list(y_test), list(model.pipeline.predict(X_test))),
        dummy=evaluate_predictions(list(y_test), list(dummy.predict(X_test))),
        params=model.params,
        cv_mean=model.cv_mean,
        cv_std=model.cv_std,
        model_path=path,
    )

    # 3. Sauvegarde : le Pipeline (TF-IDF + classifieur) et ses metadonnees.
    save_model(model, target, path)
    print(f"Modele sauvegarde dans {path}")
    return report


def log_training(target: str, report: BaselineReport) -> str:
    """Un run MLflow par entrainement : hyperparametres retenus, score CV, scores test, modele."""
    from jobscope.tracking import log_run, results_to_metrics

    return log_run(
        run_name=f"train-classical-{target}",
        tags={"kind": "training", "approach": "classical", "target": target},
        params={key.split("__")[-1]: value for key, value in report.params.items()},
        metrics={
            "cv_macro_f1_mean": report.cv_mean,
            "cv_macro_f1_std": report.cv_std,
            **results_to_metrics({target: report.model}, prefix="test_"),
            **results_to_metrics({target: report.dummy}, prefix="dummy_"),
        },
        files=[report.model_path],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=SUPPORTED_TARGETS)
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--no-track", action="store_true", help="ne pas enregistrer le run dans MLflow")
    args = parser.parse_args()
    report = run_baseline(args.target, args.data_dir, args.models_dir)
    print_comparison(report.model, report.dummy)
    if not args.no_track:
        print(f"Run MLflow : {log_training(args.target, report)}")


if __name__ == "__main__":
    main()

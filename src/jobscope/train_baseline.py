"""Entraine, evalue et sauvegarde la baseline v1.1 pour un champ cible.

Usage :
    uv run python -m jobscope.train_baseline --target seniority
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from jobscope.features import (
    build_feature_matrix,
    vectorize_train_data_and_get_trained_vectorizer,
)
from jobscope.training import (
    EvaluationResult,
    ModelArtifacts,
    evaluate,
    save_artifacts,
    train_classifier,
    train_dummy_classifier,
)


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


def run_baseline(target: str, data_dir: Path, models_dir: Path) -> BaselineReport:
    """Entraine, evalue et sauvegarde le modele pour `target`.

    Les offres dont `target` est manquant sont ignorees, au train comme au test.
    """
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv").dropna(subset=[target])

    # 1. Features : les vectorizers sont entraines sur le train uniquement.
    features_by_target, intitule_vectorizer = vectorize_train_data_and_get_trained_vectorizer(
        train, train, [target]
    )
    train_features = features_by_target[target]
    X_train = train_features.preprocessed_df
    y_train = train.loc[X_train.index, target]
    X_test = build_feature_matrix(test, intitule_vectorizer, train_features.description_vectorizer)
    y_test = test[target]

    # 2. Entrainement : vrai modele + plancher de comparaison.
    classifier = train_classifier(X_train, y_train)
    dummy = train_dummy_classifier(X_train, y_train)
    print(f"[{target}] C={classifier.C}, class_weight={classifier.class_weight}")

    # 3. Evaluation sur le test, qu'on touche pour la premiere fois ici.
    report = BaselineReport(
        model=evaluate(classifier, X_test, y_test),
        dummy=evaluate(dummy, X_test, y_test),
    )

    # 4. Sauvegarde.
    path = models_dir / f"{target}.joblib"
    save_artifacts(
        ModelArtifacts(intitule_vectorizer, train_features.description_vectorizer, classifier),
        path,
    )
    print(f"Modele sauvegarde dans {path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Champ a predire, ex. seniority")
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    report = run_baseline(args.target, args.data_dir, args.models_dir)
    print_comparison(report.model, report.dummy)


if __name__ == "__main__":
    main()

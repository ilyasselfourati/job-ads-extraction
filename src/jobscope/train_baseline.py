"""Entraine, evalue et sauvegarde la baseline v1.1 pour un champ cible.

Usage :
    uv run python -m jobscope.train_baseline --target seniority
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from jobscope.features import apply_cv_search_and_get_results, get_best_max_features
from jobscope.training import (
    EvaluationResult,
    evaluate,
    save_model,
    train_classifier,
    train_dummy_classifier,
)

TEXT_COLUMNS = ["intitule", "description"]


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
    train = pd.read_csv(data_dir / "train.csv").dropna(subset=[target])
    test = pd.read_csv(data_dir / "test.csv").dropna(subset=[target])
    X_train, y_train = train[TEXT_COLUMNS], train[target]
    X_test, y_test = test[TEXT_COLUMNS], test[target]

    # 1. Taille du vocabulaire de la description, choisie par validation croisee sur le train.
    max_features = get_best_max_features(
        apply_cv_search_and_get_results(X_train["description"], y_train)
    )

    # 2. Entrainement : vrai modele (Pipeline TF-IDF + LogisticRegression) + plancher de comparaison.
    #    Les TF-IDF sont dans le Pipeline : ils sont reentraines a chaque pli de validation croisee.
    model = train_classifier(X_train, y_train, max_features)
    dummy = train_dummy_classifier(X_train, y_train)
    clf = model.named_steps["clf"]
    print(f"[{target}] max_features={max_features}, C={clf.C}, class_weight={clf.class_weight}")

    # 3. Evaluation sur le test, qu'on touche pour la premiere fois ici.
    report = BaselineReport(
        model=evaluate(model, X_test, y_test),
        dummy=evaluate(dummy, X_test, y_test),
    )

    # 4. Sauvegarde : le Pipeline contient les TF-IDF et le classifieur.
    path = models_dir / f"{target}.joblib"
    save_model(model, path)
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

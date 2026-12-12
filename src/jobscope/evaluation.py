"""Evaluation commune a toutes les approches : on compare des predictions, pas des modeles.

Un classifieur sklearn, un LLM ou un modele fine-tune sont notes par la meme fonction,
sur le meme jeu de test : c'est ce qui rend la comparaison equitable.

Usage :
    uv run python -m jobscope.evaluation --approach classical
    uv run python -m jobscope.evaluation --approach prompted_llm
    uv run python -m jobscope.evaluation --approach prompted_llm --split train  # mise au point du prompt
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from jobscope.dataset import SUPPORTED_TARGETS, TEXT_COLUMNS, load_labeled_postings
from jobscope.extraction import Extractor, postings_from_frame


@dataclass
class EvaluationResult:
    macro_f1: float
    per_class_f1: dict[str, float]


def evaluate_predictions(y_true: Sequence[str], y_pred: Sequence[str | None]) -> EvaluationResult:
    """Macro F1 + F1 par classe.

    Une classe jamais predite (ex. 'lead' pour le dummy) obtient un F1 de 0 au lieu d'un warning.
    Une prediction absente (None : l'approche n'a pas su repondre) compte comme une erreur.
    """
    y_pred_filled = ["<none>" if label is None else label for label in y_pred]
    labels = sorted(set(y_true) | set(y_pred_filled) - {"<none>"})

    per_class = f1_score(y_true, y_pred_filled, labels=labels, average=None, zero_division=0)
    macro = f1_score(y_true, y_pred_filled, labels=labels, average="macro", zero_division=0)
    return EvaluationResult(
        macro_f1=float(macro),
        per_class_f1={label: float(score) for label, score in zip(labels, per_class, strict=True)},
    )


def evaluate_extractor(
    extractor: Extractor, test: pd.DataFrame, fields: Sequence[str]
) -> dict[str, EvaluationResult]:
    """Fait extraire chaque offre du test, puis note chaque champ (offres sans label ignorees)."""
    extractions = extractor.extract(postings_from_frame(test[TEXT_COLUMNS]))
    results = {}
    for field in fields:
        has_label = test[field].notna().to_numpy()
        y_true = [str(label) for label in test.loc[has_label, field]]
        y_pred = [
            value.value if (value := getattr(extraction, field)) is not None else None
            for extraction, keep in zip(extractions, has_label, strict=True)
            if keep
        ]
        results[field] = evaluate_predictions(y_true, y_pred)
    return results


APPROACHES = ["classical", "prompted_llm"]


def load_extractor(
    approach: str, models_dir: Path, model: str | None = None, data_dir: Path = Path("data/interim")
) -> Extractor:
    """Une entree par approche. Imports locaux : chaque approche n'installe que ce qu'elle utilise."""
    if approach == "classical":
        from jobscope.classical import ClassicalExtractor

        return ClassicalExtractor.load(models_dir)
    if approach == "prompted_llm":
        from jobscope.prompted_llm import DEFAULT_MODEL, PromptedLLMExtractor

        return PromptedLLMExtractor.from_env(
            model=model or DEFAULT_MODEL, cache_path=data_dir / "llm_cache.json"
        )
    raise ValueError(f"Approche inconnue : {approach!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalue une approche sur le jeu de test commun.")
    parser.add_argument("--approach", required=True, choices=APPROACHES)
    parser.add_argument(
        "--split",
        choices=["test", "train"],
        default="test",
        help="train : pour mettre au point le prompt sans regarder le test",
    )
    parser.add_argument("--model", help="modele du LLM (prompted_llm uniquement)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    data = load_labeled_postings(args.data_dir / f"{args.split}.csv")
    extractor = load_extractor(args.approach, args.models_dir, args.model, args.data_dir)
    results = evaluate_extractor(extractor, data, SUPPORTED_TARGETS)
    print(f"[{args.approach}] {len(data)} offres ({args.split})")
    for field, result in results.items():
        print(f"{field}: macro F1 {result.macro_f1:.3f}")
        for label, score in result.per_class_f1.items():
            print(f"  {label:<10}{score:.3f}")
    print_llm_usage(extractor)


def print_llm_usage(extractor: Extractor) -> None:
    """Pour le LLM : combien d'appels payants, combien d'echecs, combien de tokens."""
    from jobscope.prompted_llm import OpenAILabelingClient, PromptedLLMExtractor

    if not isinstance(extractor, PromptedLLMExtractor):
        return
    print(f"Appels API : {extractor.api_calls} (le reste vient du cache), echecs : {extractor.failures}")
    client = extractor.client
    if isinstance(client, OpenAILabelingClient):
        print(f"Tokens : {client.input_tokens} en entree, {client.output_tokens} en sortie")


if __name__ == "__main__":
    main()

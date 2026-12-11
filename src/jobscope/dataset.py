"""Chargement des offres annotees, validation des labels, et decoupage train/test.

Toutes les approches (A/B/C) lisent les donnees par ce module : les noms de colonnes et les
classes autorisees sont definis ici et dans `schema.py`, nulle part ailleurs.

Usage :
    uv run python -m jobscope.dataset
"""

import argparse
from enum import Enum
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from jobscope.schema import ContractType, HomeOfficePolicy, Seniority

TEXT_COLUMNS = ["intitule", "description"]

# Colonne de label -> enum de schema.py qui liste ses valeurs autorisees.
LABEL_ENUMS: dict[str, type[Enum]] = {
    "seniority": Seniority,
    "contract_type": ContractType,
    "home_office_policy": HomeOfficePolicy,
}

# Champs que la baseline v1 sait predire (contract_type : 99/100 'cdi', rien a apprendre).
SUPPORTED_TARGETS = ["seniority", "home_office_policy"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def validate_labels(df: pd.DataFrame) -> None:
    """Leve une ValueError si une colonne de label contient une valeur absente de schema.py.

    Les valeurs manquantes (NaN) sont acceptees : un champ peut ne pas etre renseigne.
    Sans cette verification, une faute de frappe ('confirmé') deviendrait une classe en plus.
    """
    problems = []
    for column, enum in LABEL_ENUMS.items():
        if column not in df.columns:
            continue
        allowed = {member.value for member in enum}
        values = df[column].dropna()
        invalid = values[~values.isin(allowed)]
        for index, value in invalid.items():
            problems.append(f"ligne {index}, {column}={value!r} (autorise : {sorted(allowed)})")
    if problems:
        raise ValueError("Labels invalides :\n" + "\n".join(problems))


def load_labeled_postings(path: Path) -> pd.DataFrame:
    """Lit un CSV d'offres annotees et verifie ses labels contre schema.py."""
    df = pd.read_csv(path)
    missing = [column for column in TEXT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path} : colonnes de texte manquantes {missing}")
    validate_labels(df)
    return df


def merge_rare_classes(values: pd.Series, min_count: int = 2) -> pd.Series:
    """Remplace les classes vues moins de `min_count` fois par la classe la plus frequente.

    Une classe avec un seul exemple ne peut pas etre a la fois dans le train et dans le test :
    le decoupage stratifie la refuse. Renvoie une nouvelle Series, l'entree n'est pas modifiee.
    """
    counts = values.value_counts()
    rare = counts[counts < min_count].index
    return values.mask(values.isin(rare), counts.index[0])


def split_train_test(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decoupage 80/20 stratifie a la fois sur seniority et home_office_policy.

    train_test_split n'accepte qu'une colonne de stratification : on en construit une
    combinee ('confirme_on_site', 'lead_hybrid', ...). Les classes trop rares sont d'abord
    fusionnees dans la classe majoritaire (ex. l'unique 'manager' devient 'confirme').
    """
    df = df.copy()
    df["seniority"] = merge_rare_classes(df["seniority"])
    strata = df["seniority"] + "_" + df["home_office_policy"].fillna("unknown")
    strata = merge_rare_classes(strata)

    train, test = train_test_split(
        df, test_size=test_size, stratify=strata, random_state=random_state
    )
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Valide les annotations et regenere train.csv / test.csv.")
    parser.add_argument("--input", type=Path, default=Path("data/interim/annotated_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim"))
    args = parser.parse_args()

    df = load_labeled_postings(args.input)
    train, test = split_train_test(df)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "train.csv", index=False)
    test.to_csv(args.output_dir / "test.csv", index=False)
    print(f"{len(train)} offres en train, {len(test)} en test -> {args.output_dir}")


if __name__ == "__main__":
    main()

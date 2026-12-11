from pathlib import Path

import pandas as pd
import pytest

from jobscope.train_baseline import run_baseline
from jobscope.training import load_model

TARGET = "home_office_policy"

# 6 exemples par classe (StratifiedKFold(n_splits=5) en exige au moins 5), plus une offre
# sans home_office_policy : c'est la particularite de ce champ par rapport a seniority.
TRAIN = pd.DataFrame(
    {
        "intitule": ["developpeur data"] * 6 + ["chef de projet"] * 6 + ["analyste"],
        "description": [
            "teletravail partiel deux jours python",
            "teletravail partiel trois jours sql",
            "teletravail partiel flexible python",
            "teletravail partiel hybride sql",
            "teletravail partiel jours python",
            "teletravail partiel flexible sql",
            "poste sur site bureau equipe",
            "poste sur site bureau client",
            "poste sur site atelier equipe",
            "poste sur site bureau usine",
            "poste sur site presence equipe",
            "poste sur site presence client",
            "offre sans information",
        ],
        TARGET: ["hybrid"] * 6 + ["on_site"] * 6 + [None],
    }
)
TEST = pd.DataFrame(
    {
        "intitule": ["developpeur data", "chef de projet", "developpeur data", "chef de projet", "analyste"],
        "description": [
            "teletravail partiel deux jours sql",
            "poste sur site bureau equipe",
            "teletravail partiel flexible python",
            "poste sur site presence client",
            "offre sans information",
        ],
        TARGET: ["hybrid", "on_site", "hybrid", "on_site", None],
    }
)


def write_split(data_dir: Path) -> None:
    data_dir.mkdir()
    TRAIN.to_csv(data_dir / "train.csv", index=False)
    TEST.to_csv(data_dir / "test.csv", index=False)


def test_run_baseline_ignores_missing_home_office_policy_rows(tmp_path: Path) -> None:
    write_split(tmp_path / "data")

    report = run_baseline(TARGET, tmp_path / "data", tmp_path / "models")

    # Aucune classe fantome "nan" : les offres sans valeur ont ete ignorees.
    assert set(report.model.per_class_f1) <= {"hybrid", "on_site"}
    assert set(report.dummy.per_class_f1) <= {"hybrid", "on_site"}
    assert 0.0 <= report.model.macro_f1 <= 1.0


def test_run_baseline_saves_a_reloadable_home_office_policy_model(tmp_path: Path) -> None:
    write_split(tmp_path / "data")

    run_baseline(TARGET, tmp_path / "data", tmp_path / "models")

    saved = load_model(tmp_path / "models" / f"{TARGET}.joblib")
    assert saved.target == TARGET
    assert list(saved.pipeline.classes_) == ["hybrid", "on_site"]
    assert list(saved.pipeline.predict(TEST[["intitule", "description"]].head(2))) == ["hybrid", "on_site"]


def test_run_baseline_refuses_an_unsupported_target(tmp_path: Path) -> None:
    write_split(tmp_path / "data")

    with pytest.raises(ValueError, match="contract_type"):
        run_baseline("contract_type", tmp_path / "data", tmp_path / "models")

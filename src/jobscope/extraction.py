"""Interface commune aux trois approches (classique, LLM avec prompt, LLM fine-tune).

Le backend et l'evaluation ne connaissent que `Extractor` : on peut changer d'approche
sans toucher au reste du code.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import pandas as pd

from jobscope.schema import Extraction, Posting


class Extractor(Protocol):
    """Toute approche qui, pour chaque offre, renvoie une Extraction (dans le meme ordre)."""

    def extract(self, postings: Sequence[Posting]) -> list[Extraction]: ...


@dataclass
class RunInfo:
    """Ce qu'une approche dit d'elle-meme pour le suivi des experiences (MLflow)."""

    params: dict[str, object] = field(default_factory=dict)  # ce qui a ete choisi
    metrics: dict[str, float] = field(default_factory=dict)  # ce que ca a coute (appels, tokens)
    texts: dict[str, str] = field(default_factory=dict)  # fichiers texte a garder (ex. le prompt)


@runtime_checkable
class Describable(Protocol):
    """Un Extractor qui sait decrire ses reglages. Optionnel : l'evaluation s'en passe."""

    def run_info(self) -> RunInfo: ...


def postings_from_frame(df: pd.DataFrame) -> list[Posting]:
    """Convertit les lignes d'un DataFrame (colonnes intitule, description) en Postings."""
    return [
        Posting(intitule=str(row.intitule), description=str(row.description))
        for row in df.itertuples(index=False)
    ]


def postings_to_frame(postings: Sequence[Posting]) -> pd.DataFrame:
    """L'inverse : le format attendu par les Pipelines sklearn."""
    return pd.DataFrame([posting.model_dump() for posting in postings], columns=["intitule", "description"])

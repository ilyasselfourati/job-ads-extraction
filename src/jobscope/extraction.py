"""Interface commune aux trois approches (classique, LLM avec prompt, LLM fine-tune).

Le backend et l'evaluation ne connaissent que `Extractor` : on peut changer d'approche
sans toucher au reste du code.
"""

from collections.abc import Sequence
from typing import Protocol

import pandas as pd

from jobscope.schema import Extraction, Posting


class Extractor(Protocol):
    """Toute approche qui, pour chaque offre, renvoie une Extraction (dans le meme ordre)."""

    def extract(self, postings: Sequence[Posting]) -> list[Extraction]: ...


def postings_from_frame(df: pd.DataFrame) -> list[Posting]:
    """Convertit les lignes d'un DataFrame (colonnes intitule, description) en Postings."""
    return [
        Posting(intitule=str(row.intitule), description=str(row.description))
        for row in df.itertuples(index=False)
    ]


def postings_to_frame(postings: Sequence[Posting]) -> pd.DataFrame:
    """L'inverse : le format attendu par les Pipelines sklearn."""
    return pd.DataFrame([posting.model_dump() for posting in postings], columns=["intitule", "description"])

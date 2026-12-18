"""Approche B : un LLM guide par un prompt (sans entrainement), vu comme un Extractor.

Le prompt reprend les regles de `docs/annotation-guide.md` : le LLM recoit les memes
consignes que l'annotateur humain. Sa reponse est contrainte par un modele Pydantic
(sorties structurees) : il ne peut repondre qu'avec des valeurs des enums de schema.py.

Chaque reponse est gardee dans un cache sur disque : relancer l'evaluation ne coute rien,
et donne exactement les memes predictions.
"""

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel

from jobscope.extraction import RunInfo
from jobscope.schema import Extraction, HomeOfficePolicy, Posting, Seniority

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_CACHE_PATH = Path("data/interim/llm_cache.json")

# A changer a chaque modification du prompt : les anciennes reponses du cache ne
# correspondent plus et seront redemandees au LLM.
PROMPT_VERSION = "v2"

INSTRUCTIONS = """\
Tu annotes des offres d'emploi francaises. Pour chaque offre (intitule + description),
donne deux champs en suivant exactement ces regles. Base-toi uniquement sur le texte.

## seniority
Valeurs : stage, junior, confirme, senior, lead, manager.
Applique la premiere regle qui s'applique, dans cet ordre :
1. Indice explicite dans l'intitule : "Stagiaire"/"Stage" -> stage, "Junior" -> junior,
   "Confirme" -> confirme, "Senior" -> senior, "Lead" -> lead.
2. Annees d'experience dans la description : 0 a 2 ans -> junior, 3 a 5 -> confirme,
   6 a 8 -> senior, 9 et plus -> lead.
3. Management d'equipe (recruter, encadrer, "manager une equipe de N personnes") -> manager,
   quel que soit le nombre d'annees.
4. Offre de stage -> stage. Alternance ou apprentissage -> junior.
5. Mention "debutant accepte" -> junior.
6. Rien de tout cela : confirme.
Si l'offre donne une fourchette ("junior a confirme", "2 a 5 ans"), prends la borne basse.
Un minimum ("5 ans minimum", "au moins 5 ans", "plus de 5 ans") compte comme ce nombre
d'annees : 5 ans -> confirme.

## home_office_policy
Valeurs : on_site, hybrid, remote.
1. "100% teletravail", "full remote", "teletravail total" -> remote.
2. Teletravail partiel ("N jours de teletravail par semaine", "teletravail possible",
   "hybride") -> hybrid.
3. Aucune mention du teletravail -> on_site.
"""


class LLMLabels(BaseModel):
    """Le format de reponse impose au LLM : deux champs, valeurs des enums uniquement."""

    seniority: Seniority
    home_office_policy: HomeOfficePolicy


class LabelingClient(Protocol):
    """Ce dont l'extracteur a besoin d'un LLM. Les tests en fournissent un faux."""

    model: str

    def label(self, instructions: str, posting_text: str) -> LLMLabels | None: ...


class OpenAILabelingClient:
    """Appelle l'API OpenAI (Responses API) avec une sortie structuree."""

    def __init__(
        self, api_key: str, model: str = DEFAULT_MODEL, *,
        max_output_tokens: int | None = None,
    ) -> None:
        from openai import OpenAI, omit

        self.model = model
        self.max_output_tokens = max_output_tokens if max_output_tokens is not None else omit
        self._client = OpenAI(api_key=api_key)
        if max_output_tokens is not None:
            # Une réservation de la démo couvre une seule tentative HTTP.
            self._client = self._client.with_options(max_retries=0, timeout=20.0)
        self.input_tokens = 0
        self.output_tokens = 0

    def label(self, instructions: str, posting_text: str) -> LLMLabels | None:
        response = self._client.responses.parse(
            model=self.model,
            instructions=instructions,
            input=posting_text,
            text_format=LLMLabels,
            max_output_tokens=self.max_output_tokens,
            store=False,
        )
        if response.usage is not None:
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
        # None si le modele a refuse ou n'a pas produit de reponse valide.
        return response.output_parsed


def read_api_key() -> str:
    """Lit la cle dans le .env du projet (OPENAI_API_KEY, ou OPENAI_KEY)."""
    load_dotenv(find_dotenv(usecwd=True))
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")
    if not key:
        raise RuntimeError("Cle OpenAI introuvable : ajoute OPENAI_API_KEY=... dans le fichier .env")
    return key


class ResponseCache:
    """Un fichier JSON : cle (modele + prompt + offre) -> labels renvoyes par le LLM."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, str]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    @staticmethod
    def key(model: str, instructions: str, posting_text: str) -> str:
        content = f"{model}\n\0{PROMPT_VERSION}\n\0{instructions}\n\0{posting_text}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMLabels | None:
        entry = self._entries.get(key)
        return LLMLabels.model_validate(entry) if entry is not None else None

    def put(self, key: str, labels: LLMLabels) -> None:
        self._entries[key] = labels.model_dump(mode="json")
        # Ecrit a chaque reponse : une evaluation interrompue ne perd rien de ce qui est paye.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._entries, indent=1, sort_keys=True), encoding="utf-8")


def format_posting(posting: Posting) -> str:
    return f"Intitule : {posting.intitule}\n\nDescription :\n{posting.description}"


class PromptedLLMExtractor:
    """Une requete au LLM par offre (ou une lecture du cache si l'offre a deja ete vue)."""

    def __init__(self, client: LabelingClient, cache: ResponseCache | None = None) -> None:
        self.client = client
        self.cache = cache
        self.api_calls = 0
        self.failures = 0

    @classmethod
    def from_env(
        cls, model: str = DEFAULT_MODEL, cache_path: Path = DEFAULT_CACHE_PATH
    ) -> "PromptedLLMExtractor":
        return cls(OpenAILabelingClient(read_api_key(), model), ResponseCache(cache_path))

    def extract(self, postings: Sequence[Posting]) -> list[Extraction]:
        return [self._extract_one(posting) for posting in postings]

    def run_info(self) -> RunInfo:
        """Modele, version du prompt, et ce que la derniere extraction a coute."""
        metrics = {"api_calls": float(self.api_calls), "failures": float(self.failures)}
        if isinstance(self.client, OpenAILabelingClient):
            metrics["input_tokens"] = float(self.client.input_tokens)
            metrics["output_tokens"] = float(self.client.output_tokens)
        return RunInfo(
            params={"model": self.client.model, "prompt_version": PROMPT_VERSION},
            metrics=metrics,
            texts={"prompt.txt": INSTRUCTIONS},
        )

    def _extract_one(self, posting: Posting) -> Extraction:
        text = format_posting(posting)
        key = ResponseCache.key(self.client.model, INSTRUCTIONS, text)
        labels = self.cache.get(key) if self.cache is not None else None
        if labels is None:
            self.api_calls += 1
            labels = self.client.label(INSTRUCTIONS, text)
            if labels is None:
                # Pas de reponse exploitable : l'evaluation la comptera comme une erreur.
                self.failures += 1
                return Extraction()
            if self.cache is not None:
                self.cache.put(key, labels)
        return Extraction(seniority=labels.seniority, home_office_policy=labels.home_office_policy)

from pathlib import Path

import pytest

from jobscope.prompted_llm import (
    LLMLabels,
    PromptedLLMExtractor,
    ResponseCache,
    read_api_key,
)
from jobscope.schema import Extraction, HomeOfficePolicy, Posting, Seniority


class FakeClient:
    """Remplace l'API : aucun appel reseau, aucun cout. Repond 'senior' si le mot est dans l'offre."""

    model = "fake-model"

    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def label(self, instructions: str, posting_text: str) -> LLMLabels | None:
        self.calls += 1
        if self.fail:
            return None
        seniority = Seniority.SENIOR if "Senior" in posting_text else Seniority.JUNIOR
        return LLMLabels(seniority=seniority, home_office_policy=HomeOfficePolicy.HYBRID)


POSTINGS = [
    Posting(intitule="Developpeur Senior", description="Python, 2 jours de teletravail"),
    Posting(intitule="Developpeur", description="Debutant accepte"),
]


def test_extract_returns_one_extraction_per_posting_in_order() -> None:
    extractions = PromptedLLMExtractor(FakeClient()).extract(POSTINGS)

    assert [e.seniority for e in extractions] == [Seniority.SENIOR, Seniority.JUNIOR]
    assert all(e.home_office_policy == HomeOfficePolicy.HYBRID for e in extractions)
    # Champ hors du perimetre de la v1.2 : laisse vide.
    assert all(e.contract_type is None for e in extractions)


def test_cache_avoids_paying_twice_for_the_same_posting(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    first_client = FakeClient()
    PromptedLLMExtractor(first_client, ResponseCache(cache_path)).extract(POSTINGS)

    # Nouveau processus (cache relu depuis le disque) : plus aucun appel au LLM.
    second_client = FakeClient()
    extractor = PromptedLLMExtractor(second_client, ResponseCache(cache_path))
    extractions = extractor.extract(POSTINGS)

    assert first_client.calls == 2
    assert second_client.calls == 0
    assert extractor.api_calls == 0
    assert extractions[0].seniority == Seniority.SENIOR


def test_cache_key_changes_with_the_model_and_the_posting() -> None:
    key = ResponseCache.key("model-a", "consignes", "offre 1")

    assert key == ResponseCache.key("model-a", "consignes", "offre 1")
    assert key != ResponseCache.key("model-b", "consignes", "offre 1")
    assert key != ResponseCache.key("model-a", "consignes", "offre 2")


def test_a_failed_answer_becomes_an_empty_extraction_and_is_not_cached(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.json")
    extractor = PromptedLLMExtractor(FakeClient(fail=True), cache)

    extractions = extractor.extract(POSTINGS[:1])

    assert extractions == [Extraction()]
    assert extractor.failures == 1
    assert not (tmp_path / "cache.json").exists()


def test_read_api_key_explains_what_to_do_when_the_key_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # pas de .env ici
    monkeypatch.setattr("jobscope.prompted_llm.find_dotenv", lambda usecwd: "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        read_api_key()


def test_run_info_reports_model_prompt_and_usage() -> None:
    extractor = PromptedLLMExtractor(FakeClient())
    extractor.extract(POSTINGS)

    info = extractor.run_info()

    assert info.params["model"] == "fake-model"
    assert info.metrics["api_calls"] == 2.0
    assert "home_office_policy" in info.texts["prompt.txt"]

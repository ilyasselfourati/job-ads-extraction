from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from jobscope.api.demo import DemoRequest
from jobscope.api.main import app
from jobscope.api.usage import Usage, visitor_id
from jobscope.prompted_llm import LLMLabels
from jobscope.schema import Extraction, HomeOfficePolicy, Seniority

AD = {"text": "Développeur Python\nTélétravail deux jours par semaine."}


@pytest.fixture
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JOBSCOPE_LLM_DAILY_CALLS", "2")
    monkeypatch.setenv("JOBSCOPE_LLM_TOTAL_CALLS", "3")
    monkeypatch.setenv("JOBSCOPE_API_KEY", "test-only")
    with (
        patch("jobscope.api.demo.read_api_key", return_value="offline"),
        patch("openai.OpenAI") as sdk,
        patch("jobscope.api.main.ClassicalExtractor.load") as load,
    ):
        load.return_value.extract.return_value = [
            Extraction(
                seniority=Seniority.JUNIOR, home_office_policy=HomeOfficePolicy.ON_SITE
            )
        ]
        sdk.return_value.with_options.return_value.responses.parse.return_value = Mock(
            usage=None,
            output_parsed=LLMLabels(
                seniority=Seniority.SENIOR, home_office_policy=HomeOfficePolicy.HYBRID
            ),
        )
        yield sdk


def local_client(host: str = "127.0.0.1") -> TestClient:
    return TestClient(app, client=(host, 50000))


def test_one_or_multiple_lines() -> None:
    paragraph = "Une annonce en un paragraphe."
    assert DemoRequest(text=paragraph).posting().description == paragraph
    posting = DemoRequest(**AD).posting()
    assert posting.intitule == "Développeur Python"
    assert posting.description == "Télétravail deux jours par semaine."


def test_demo_public_but_extract_still_private(provider: Mock) -> None:
    with local_client() as api:
        assert (
            api.post("/extract", json={"intitule": "x", "description": "y"}).status_code
            == 401
        )
        first = api.post("/demo/analyze", json=AD)
        assert first.status_code == 200
        assert first.json()["classical"]["seniority"] == "junior"
        assert first.json()["prompted_llm"]["cached"] is False
        assert "offline" not in first.text
        provider.return_value.with_options.assert_called_once_with(
            max_retries=0, timeout=20.0
        )
        parse = provider.return_value.with_options.return_value.responses.parse
        assert parse.call_args.kwargs["max_output_tokens"] == 256
        assert parse.call_args.kwargs["store"] is False
    with local_client() as api:
        assert (
            api.post("/demo/analyze", json=AD).json()["prompted_llm"]["cached"] is True
        )
        parse.assert_called_once()


def test_invalid_requests_do_not_consume_quota(provider: Mock) -> None:
    with local_client() as api:
        for data in (
            {"text": "   "},
            {"text": "x" * 6001},
            {**AD, "approach": "both"},
            {},
        ):
            assert api.post("/demo/analyze", json=data).status_code == 422
        assert api.post("/demo/analyze", json={"text": "x" * 25000}).status_code == 413
        assert api.post("/demo/analyze", content="bad").status_code == 415
        assert (
            api.post(
                "/demo/analyze", json=AD, headers={"Sec-Fetch-Site": "cross-site"}
            ).status_code
            == 403
        )
        provider.assert_not_called()
        for _ in range(5):
            assert api.post("/demo/analyze", json=AD).status_code == 200
    with local_client() as api:
        assert (
            api.post(
                "/demo/analyze", json=AD, headers={"X-Forwarded-For": "192.0.2.8"}
            ).status_code
            == 429
        )
    with local_client("192.0.2.9") as api:
        assert api.post("/demo/analyze", json=AD).status_code == 200


def test_spend_cap_counts_failures_and_is_shared_across_routes(provider: Mock) -> None:
    parse = provider.return_value.with_options.return_value.responses.parse
    parse.side_effect = RuntimeError("private-error")
    with local_client() as api:
        first = api.post("/demo/analyze", json=AD)
        assert first.status_code == 200 and "llm_error" in first.json()
        assert "private-error" not in first.text
        second = api.post(
            "/extract",
            headers={"X-API-Key": "test-only"},
            json={"intitule": "Test", "description": "Poste", "approach": "both"},
        )
        assert "classical" in second.json() and "llm_error" in second.json()
    with local_client("192.0.2.2") as api:
        result = api.post("/demo/analyze", json=AD).json()
        assert "plafond" in result["llm_error"]
        assert "classical" in result and "prompted_llm" not in result
        assert parse.call_count == 2


def test_cache_still_works_at_limit(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JOBSCOPE_LLM_TOTAL_CALLS", "1")
    with local_client() as api:
        assert "prompted_llm" in api.post("/demo/analyze", json=AD).json()
        assert "llm_error" in api.post("/demo/analyze", json={"text": "autre"}).json()
        assert api.post("/demo/analyze", json=AD).json()["prompted_llm"]["cached"]
    provider.return_value.with_options.return_value.responses.parse.assert_called_once()


def test_missing_configuration_and_storage_failure(provider: Mock) -> None:
    with (
        local_client() as api,
        patch("jobscope.api.demo.read_api_key", side_effect=RuntimeError),
    ):
        result = api.post("/demo/analyze", json=AD).json()
        assert "configuré" in result["llm_error"] and "classical" in result
        app.state.usage.path = Path.cwd()
        assert api.post("/demo/analyze", json=AD).status_code == 503
        provider.assert_not_called()


@pytest.mark.parametrize("value", ["invalid", "-1", "0"])
def test_invalid_budget_fails_closed(
    value: str, provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JOBSCOPE_LLM_DAILY_CALLS", value)
    with local_client() as api:
        assert "plafond" in api.post("/demo/analyze", json=AD).json()["llm_error"]
    provider.return_value.with_options.return_value.responses.parse.assert_not_called()


def test_atomic_quotas_across_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JOBSCOPE_LLM_DAILY_CALLS", "3")
    monkeypatch.setenv("JOBSCOPE_LLM_TOTAL_CALLS", "4")

    def reserve(visitor: bool) -> int:
        usage = Usage(tmp_path / "usage.db")
        try:
            if visitor:
                usage.reserve_visit("::1")
            else:
                usage.reserve_call()
        except HTTPException as exc:
            assert exc.status_code == 429
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, [True] * 12)) == 5
        assert sum(pool.map(reserve, [False] * 12)) == 3
    assert visitor_id("::ffff:127.0.0.1") == visitor_id("127.0.0.1")
    assert visitor_id("2001:db8::1") == visitor_id("2001:db8::2")

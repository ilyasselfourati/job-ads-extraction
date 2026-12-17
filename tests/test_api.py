from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from secrets import token_hex
from threading import Barrier
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from jobscope.api.main import app
from jobscope.classical import ClassicalExtractor
from jobscope.prompted_llm import LLMLabels, PromptedLLMExtractor, ResponseCache
from jobscope.schema import Extraction, HomeOfficePolicy, Posting, Seniority

AD = {"intitule": "Développeur", "description": "Python et SQL"}


@pytest.fixture
def classical() -> Mock:
    extractor = Mock(spec=ClassicalExtractor)
    extractor.extract.return_value = [
        Extraction(
            seniority=Seniority.JUNIOR, home_office_policy=HomeOfficePolicy.ON_SITE
        )
    ]
    return extractor


@pytest.fixture
def llm_factory(tmp_path: Path) -> Iterator[Mock]:
    client = Mock(model="fake")
    client.label.return_value = LLMLabels(
        seniority=Seniority.SENIOR, home_office_policy=HomeOfficePolicy.HYBRID
    )
    llm = PromptedLLMExtractor(client, ResponseCache(tmp_path / "cache.json"))
    with patch.object(PromptedLLMExtractor, "from_env", return_value=llm) as factory:
        yield factory


@pytest.fixture
def api(
    classical: Mock, llm_factory: Mock, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    key = token_hex(32)
    monkeypatch.setenv("JOBSCOPE_API_KEY", key)
    with patch.object(ClassicalExtractor, "load", return_value=classical) as load:
        with TestClient(app, headers={"X-API-Key": key}) as client:
            load.assert_called_once_with(Path("models"))
            yield client
        load.assert_called_once()


@pytest.mark.parametrize("approach", ["classical", "prompted_llm", "both"])
def test_access_denied_before_prediction(
    api: TestClient, classical: Mock, llm_factory: Mock, approach: str
) -> None:
    del api.headers["X-API-Key"]
    wrong = token_hex(32)
    for headers in ({}, {"X-API-Key": wrong}):
        response = api.post(
            "/extract", json={**AD, "approach": approach}, headers=headers
        )
        assert response.status_code == 401
        assert wrong not in response.text
    classical.extract.assert_not_called()
    llm_factory.assert_not_called()


@pytest.mark.parametrize("config", ["missing", "blank", "same_as_openai"])
def test_unusable_key_blocks_access(
    api: TestClient,
    classical: Mock,
    llm_factory: Mock,
    monkeypatch: pytest.MonkeyPatch,
    config: str,
) -> None:
    if config == "missing":
        monkeypatch.delenv("JOBSCOPE_API_KEY")
    elif config == "blank":
        monkeypatch.setenv("JOBSCOPE_API_KEY", "   ")
    else:
        monkeypatch.setenv("OPENAI_API_KEY", api.headers["X-API-Key"])
    assert api.post("/extract", json={**AD, "approach": "both"}).status_code == 503
    classical.extract.assert_not_called()
    llm_factory.assert_not_called()


def test_swagger_documents_auth_without_requiring_it(api: TestClient) -> None:
    key = api.headers.pop("X-API-Key")
    docs = api.get("/docs")
    assert docs.status_code == 200
    schema = api.get("/openapi.json")
    assert schema.status_code == 200
    assert key not in docs.text and key not in schema.text
    spec = schema.json()
    assert spec["components"]["securitySchemes"]["JobScope"]["name"] == "X-API-Key"
    assert spec["paths"]["/extract"]["post"]["security"] == [{"JobScope": []}]


def test_default_and_swagger_example_are_local(
    api: TestClient, llm_factory: Mock
) -> None:
    schema = api.get("/openapi.json").json()
    example = schema["components"]["schemas"]["ExtractRequest"]["examples"][0]
    assert example["approach"] == "classical"
    for body in (AD, example):
        response = api.post("/extract", json=body)
        assert response.status_code == 200
        result = response.json()
        assert set(result) == {"classical"}
        assert result["classical"]["seniority"] == "junior"
        assert result["classical"]["home_office_policy"] == "on_site"
        assert result["classical"]["duration_ms"] >= 0
    llm_factory.assert_not_called()


def test_llm_then_both_reuses_cache(
    api: TestClient, classical: Mock, llm_factory: Mock
) -> None:
    first = api.post("/extract", json={**AD, "approach": "prompted_llm"})
    assert first.status_code == 200
    assert set(first.json()) == {"prompted_llm"}
    prediction = first.json()["prompted_llm"]
    assert prediction["seniority"] == "senior"
    assert prediction["home_office_policy"] == "hybrid"
    assert prediction["duration_ms"] >= 0
    assert prediction["cached"] is False
    classical.extract.assert_not_called()

    second = api.post("/extract", json={**AD, "approach": "both"})
    assert second.status_code == 200
    assert second.json()["classical"]["seniority"] == "junior"
    assert second.json()["prompted_llm"]["cached"] is True
    classical.extract.assert_called_once_with([Posting(**AD)])
    llm_factory.assert_called_once()
    llm_factory.return_value.client.label.assert_called_once()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"intitule": "test"},
        {**AD, "intitule": "  "},
        {**AD, "description": ""},
        {**AD, "description": "\n\t"},
        {**AD, "description": 42},
        {**AD, "approach": "unknown"},
        {**AD, "api_key": "secret-test"},
    ],
)
def test_invalid_input(
    api: TestClient, classical: Mock, llm_factory: Mock, body: dict[str, object]
) -> None:
    response = api.post("/extract", json=body)
    assert response.status_code == 422
    assert "secret-test" not in response.text
    classical.extract.assert_not_called()
    llm_factory.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "status"), [("config", 503), ("error", 502), ("empty", 502)]
)
def test_llm_failure_keeps_classical_result(
    api: TestClient, llm_factory: Mock, failure: str, status: int
) -> None:
    if failure == "config":
        llm_factory.side_effect = RuntimeError("secret-test")
    elif failure == "error":
        llm_factory.return_value.client.label.side_effect = RuntimeError("secret-test")
    else:
        llm_factory.return_value.client.label.return_value = None

    alone = api.post("/extract", json={**AD, "approach": "prompted_llm"})
    assert alone.status_code == status
    assert "secret-test" not in alone.text
    both = api.post("/extract", json={**AD, "approach": "both"})
    assert both.status_code == 200
    assert both.json()["classical"]["seniority"] == "junior"
    assert both.json()["llm_error"] == alone.json()["detail"]
    assert "prompted_llm" not in both.json()
    assert "secret-test" not in both.text


def test_concurrent_requests_share_one_llm_call(
    api: TestClient, llm_factory: Mock
) -> None:
    start = Barrier(4)

    def send() -> bool:
        start.wait(timeout=10)
        response = api.post("/extract", json={**AD, "approach": "prompted_llm"})
        assert response.status_code == 200
        return bool(response.json()["prompted_llm"]["cached"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(send) for _ in range(4)]
        assert sum(f.result() for f in futures) == 3
    llm_factory.assert_called_once()
    llm_factory.return_value.client.label.assert_called_once()

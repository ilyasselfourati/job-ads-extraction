import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from jobscope.api.main import app
from jobscope.api.tracing import TraceExporter
from jobscope.prompted_llm import DEFAULT_MODEL, INSTRUCTIONS, PROMPT_VERSION, LLMLabels
from jobscope.schema import Extraction, HomeOfficePolicy, Seniority

AD = {"intitule": "PRIVATE_TITLE", "description": "PRIVATE_BODY"}
ADDRESS = "192.0.2.23"


@pytest.fixture
def offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Mock, Mock]]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JOBSCOPE_TRACING", "1")
    monkeypatch.setenv("JOBSCOPE_MLFLOW_URI", "http://127.0.0.1:5099")
    monkeypatch.setenv("JOBSCOPE_MLFLOW_EXPERIMENT", "offline")
    monkeypatch.setenv("JOBSCOPE_API_KEY", "PRIVATE_KEY")
    monkeypatch.setenv("JOBSCOPE_LLM_DAILY_CALLS", "5")
    monkeypatch.setenv("JOBSCOPE_LLM_TOTAL_CALLS", "10")
    with (
        patch("jobscope.api.demo.read_api_key", return_value="PRIVATE_VENDOR_KEY"),
        patch("openai.OpenAI") as sdk,
        patch("jobscope.api.main.ClassicalExtractor.load") as load,
        patch("requests.Session.get") as get,
        patch("requests.Session.post", return_value=Mock(status_code=200)) as post,
    ):
        get.return_value.json.return_value = {
            "experiment": {
                "name": "offline",
                "experiment_id": "1",
                "lifecycle_stage": "active",
            }
        }
        load.return_value.extract.return_value = [
            Extraction(
                seniority=Seniority.JUNIOR, home_office_policy=HomeOfficePolicy.ON_SITE
            )
        ]
        parse = sdk.return_value.with_options.return_value.responses.parse
        parse.return_value = Mock(
            usage=Mock(input_tokens=19, output_tokens=4),
            output_text="PRIVATE_OUTPUT",
            output_parsed=LLMLabels(
                seniority=Seniority.SENIOR, home_office_policy=HomeOfficePolicy.HYBRID
            ),
        )
        yield post, parse


def client() -> TestClient:
    return TestClient(
        app, client=(ADDRESS, 50000), headers={"X-API-Key": "PRIVATE_KEY"}
    )


def captures(post: Mock) -> list[list[dict[str, Any]]]:
    traces = []
    for call in post.call_args_list:
        assert call.args == ("http://127.0.0.1:5099/v1/traces",)
        assert call.kwargs["headers"]["x-mlflow-experiment-id"] == "1"
        content = call.kwargs["data"]
        assert all(
            marker not in content
            for marker in ("PRIVATE_", ADDRESS, INSTRUCTIONS[:40], "Traceback")
        )
        spans = json.loads(content)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert len({span["traceId"] for span in spans}) == 1
        assert all(
            int(s["startTimeUnixNano"]) <= int(s["endTimeUnixNano"]) for s in spans
        )
        traces.append(spans)
    return traces


def test_export_to_isolated_mlflow(
    local_mlflow: MlflowClient, offline: tuple[Mock, Mock]
) -> None:
    from mlflow.server.otel_api import otel_router

    post, parse = offline
    with client() as api:
        assert (
            api.post(
                "/demo/analyze", json={"text": "PRIVATE_TITLE\nPRIVATE_BODY"}
            ).status_code
            == 200
        )
        assert api.post("/extract", json={**AD, "approach": "both"}).status_code == 200
    parse.assert_called_once()
    assert len(captures(post)) == 2

    # Rejouer les enveloppes OTLP dans le vrai décodeur MLflow, sans réseau.
    experiment = local_mlflow.create_experiment("offline")
    receiver = FastAPI()
    receiver.include_router(otel_router)
    with (
        patch(
            "mlflow.server.otel_api._get_tracking_store",
            return_value=local_mlflow._tracking_client.store,
        ),
        TestClient(receiver) as server,
    ):
        for call in post.call_args_list:
            headers = {**call.kwargs["headers"], "x-mlflow-experiment-id": experiment}
            assert (
                server.post(
                    "/v1/traces", content=call.kwargs["data"], headers=headers
                ).status_code
                == 200
            )
    traces = local_mlflow.search_traces(locations=[experiment])
    assert len(traces) == 2
    miss, hit = sorted(traces, key=lambda tr: tr.info.tags["route"])
    assert miss.info.tags["outcome"] == "ok"
    assert miss.info.tags["approach"] == "both"
    spans = {span.name: span for span in miss.data.spans}
    root = spans["POST /demo/analyze"]
    assert root.inputs == {"route": "/demo/analyze", "approach": "both"}
    assert root.outputs["classical"]["seniority"] == "junior"
    assert root.outputs["prompted_llm"]["home_office_policy"] == "hybrid"
    assert spans["classical.predict"].parent_id == root.span_id
    assert spans["prompted_llm"].parent_id == root.span_id
    assert spans["cache.lookup"].outputs == {"cache": "MISS"}
    llm = spans["openai.responses"]
    assert (
        llm.parent_id
        == spans["cache.lookup"].parent_id
        == spans["prompted_llm"].span_id
    )
    assert llm.span_type == "LLM"
    assert llm.get_attribute("mlflow.llm.model") == DEFAULT_MODEL
    assert llm.get_attribute("jobscope.prompt_version") == PROMPT_VERSION
    assert miss.info.token_usage == {
        "input_tokens": 19,
        "output_tokens": 4,
        "total_tokens": 23,
    }
    assert not hit.info.token_usage
    assert not any(span.span_type == "LLM" for span in hit.data.spans)
    assert any(span.outputs == {"cache": "HIT"} for span in hit.data.spans)
    assert "PRIVATE_" not in miss.to_json() + hit.to_json()


def test_failure_and_degradation(offline: tuple[Mock, Mock]) -> None:
    post, parse = offline
    parse.side_effect = RuntimeError("PRIVATE_VENDOR_ERROR")
    with client() as api:
        assert (
            api.post("/extract", json={**AD, "approach": "prompted_llm"}).status_code
            == 502
        )
        result = api.post("/demo/analyze", json={"text": "PRIVATE_BODY"})
        assert result.status_code == 200 and "llm_error" in result.json()
    failure, partial = captures(post)
    assert failure[0]["status"]["code"] == 2
    assert partial[0]["status"]["code"] == 1
    assert "degraded" in json.dumps(partial[0])
    for trace in (failure, partial):
        assert trace[-1]["name"] == "openai.responses"
        assert trace[-1]["status"]["code"] == 2
        assert "mlflow.chat.tokenUsage" not in json.dumps(trace)


def test_no_provider_span_on_quota(
    offline: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    post, parse = offline
    monkeypatch.setenv("JOBSCOPE_LLM_DAILY_CALLS", "0")
    with client() as api:
        assert (
            api.post("/demo/analyze", json={"text": "PRIVATE_TEXT"}).status_code == 200
        )
    parse.assert_not_called()
    (trace,) = captures(post)
    assert "MISS" in json.dumps(trace)
    assert not any(span["name"] == "openai.responses" for span in trace)


def test_interleaved_requests_and_usage(offline: tuple[Mock, Mock]) -> None:
    post, _ = offline
    with client() as api, ThreadPoolExecutor(max_workers=5) as pool:

        def send(i: int) -> int:
            return api.post(
                "/extract",
                json={
                    **AD,
                    "description": f"PRIVATE_{i}",
                    "approach": "classical" if i % 2 else "both",
                },
            ).status_code

        assert list(pool.map(send, range(8))) == [200] * 8
    traces = captures(post)
    assert len({trace[0]["traceId"] for trace in traces}) == 8
    assert sorted(map(len, traces)) == [2] * 4 + [5] * 4
    for trace in traces:
        assert trace[1]["parentSpanId"] == trace[0]["spanId"]
        if len(trace) > 2:
            attrs = {
                a["key"]: a["value"]["stringValue"] for a in trace[-1]["attributes"]
            }
            assert json.loads(attrs["mlflow.chat.tokenUsage"])["total_tokens"] == 23


def test_export_failure_does_not_block(
    offline: tuple[Mock, Mock], caplog: pytest.LogCaptureFixture
) -> None:
    post, _ = offline
    waiting, release = Event(), Event()

    def fail(*args: Any, **kwargs: Any) -> None:
        waiting.set()
        release.wait(5)
        raise RuntimeError("PRIVATE_EXPORT_ERROR")

    post.side_effect = fail
    with client() as api:
        try:
            assert api.post("/extract", json=AD).status_code == 200
            assert waiting.wait(2)
            assert api.post("/extract", json=AD).status_code == 200
            assert post.call_count == 1
        finally:
            release.set()
    assert len(captures(post)) == 2
    assert "PRIVATE_" not in caplog.text


def test_tracing_disabled(
    offline: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    post, _ = offline
    monkeypatch.setenv("JOBSCOPE_TRACING", "false")
    with client() as api:
        assert api.post("/extract", json=AD).status_code == 200
    post.assert_not_called()
    monkeypatch.setenv("JOBSCOPE_TRACING", "true")
    monkeypatch.setenv("JOBSCOPE_MLFLOW_URI", "https://example.org")
    assert TraceExporter.from_env() is None

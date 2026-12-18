"""Traces web MLflow via OTLP/HTTP, sans autolog ni état global du SDK MLflow."""

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from secrets import token_hex
from threading import Event, Thread
from time import time_ns
from urllib.parse import urlsplit

import requests
from fastapi import HTTPException

from jobscope.prompted_llm import LLMLabels, ResponseCache

logger = logging.getLogger(__name__)


@dataclass
class Span:
    """Seules les valeurs explicitement affectées ici sont exportées."""

    name: str
    kind: str
    start: int = field(default_factory=time_ns)
    end: int = 0
    failed: bool = False
    attributes: dict[str, object] = field(default_factory=dict)
    outputs: dict[str, object] = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)

    def otlp(
        self, trace_id: str, parent: str | None = None
    ) -> Iterator[dict[str, object]]:
        span_id = token_hex(8)
        attrs = {
            "mlflow.spanType": self.kind,
            "mlflow.spanOutputs": self.outputs,
            **self.attributes,
        }
        # MLflow décode les objets JSON des attributs OTLP (sorties, tokenUsage).
        yield {
            "traceId": trace_id,
            "spanId": span_id,
            **({"parentSpanId": parent} if parent else {}),
            "name": self.name,
            "startTimeUnixNano": str(self.start),
            "endTimeUnixNano": str(self.end),
            "status": {"code": 2 if self.failed else 1},
            "attributes": [
                {
                    "key": key,
                    "value": {
                        "stringValue": value
                        if isinstance(value, str)
                        else json.dumps(value)
                    },
                }
                for key, value in attrs.items()
            ],
        }
        for child in self.children:
            yield from child.otlp(trace_id, span_id)


_current: ContextVar[Span | None] = ContextVar("jobscope_span", default=None)


@contextmanager
def step(name: str, kind: str) -> Iterator[Span]:
    span = Span(name, kind)
    parent = _current.get()
    if parent is not None:
        parent.children.append(span)
    token = _current.set(span)
    try:
        yield span
    except Exception as exc:
        span.failed = True
        # Ni str(exc), ni traceback, ni arguments implicites de la fonction.
        span.outputs["error"] = (
            f"http_{exc.status_code}" if isinstance(exc, HTTPException) else "failed"
        )
        raise
    finally:
        span.end = time_ns()
        _current.reset(token)


class WebCache(ResponseCache):
    def get(self, key: str) -> LLMLabels | None:
        with step("cache.lookup", "MEMORY") as span:
            labels = super().get(key)
            span.outputs["cache"] = "HIT" if labels is not None else "MISS"
            return labels


class TraceExporter:
    """Un seul fil d'export pour le processus. La file ne contient que des spans filtrés."""

    def __init__(self, uri: str, experiment: str) -> None:
        self.uri = uri.rstrip("/")
        self.experiment = experiment
        self.pending: Queue[Span] = Queue(maxsize=128)
        self.stopping = Event()
        self.worker = Thread(target=self._run, name="jobscope-mlflow", daemon=True)

    @classmethod
    def from_env(cls) -> "TraceExporter | None":
        if os.getenv("JOBSCOPE_TRACING", "").lower() not in {"1", "true", "yes"}:
            return None
        uri = os.getenv("JOBSCOPE_MLFLOW_URI", "http://127.0.0.1:5000")
        name = os.getenv("JOBSCOPE_MLFLOW_EXPERIMENT", "jobscope")
        try:
            url = urlsplit(uri)
            if (
                url.scheme not in {"http", "https"}
                or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username
                or url.password
                or url.query
                or url.fragment
                or not name
            ):
                raise ValueError
            exporter = cls(uri, name)
            exporter.worker.start()
            return exporter
        except (ValueError, RuntimeError):
            logger.warning(
                "Traces MLflow désactivées. Vérifiez la configuration locale."
            )
            return None

    def submit(self, root: Span) -> None:
        try:
            self.pending.put_nowait(root)
        except Full:
            logger.warning("File MLflow pleine. Trace ignorée.")

    def close(self) -> None:
        self.stopping.set()
        self.worker.join(timeout=2)

    def _run(self) -> None:
        with requests.Session() as session:
            session.trust_env = False
            while not self.stopping.is_set() or not self.pending.empty():
                try:
                    root = self.pending.get(timeout=0.1)
                except Empty:
                    continue
                try:
                    self._send(session, root)
                except Exception:  # noqa: BLE001 - ne jamais journaliser une réponse du serveur
                    logger.warning("Export MLflow indisponible. Trace ignorée.")
                finally:
                    self.pending.task_done()

    def _send(self, session: requests.Session, root: Span) -> None:
        # Ne jamais créer d'expérience, de base locale de secours ni de run.
        lookup = session.get(
            f"{self.uri}/api/2.0/mlflow/experiments/get-by-name",
            params={"experiment_name": self.experiment},
            timeout=1,
            allow_redirects=False,
        )
        lookup.raise_for_status()
        experiment = lookup.json()["experiment"]
        if (
            experiment["name"] != self.experiment
            or experiment["lifecycle_stage"] != "active"
        ):
            raise ValueError
        scope = {"scope": {"name": "jobscope"}, "spans": list(root.otlp(token_hex(16)))}
        response = session.post(
            f"{self.uri}/v1/traces",
            headers={
                "x-mlflow-experiment-id": str(experiment["experiment_id"]),
                "Content-Type": "application/json",
            },
            data=json.dumps({"resourceSpans": [{"scopeSpans": [scope]}]}),
            timeout=2,
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise ValueError


@contextmanager
def analysis_trace(
    exporter: TraceExporter | None, route: str, approach: str
) -> Iterator[Span]:
    try:
        with step(f"POST {route}", "WORKFLOW") as root:
            root.attributes["mlflow.spanInputs"] = {
                "route": route,
                "approach": approach,
            }
            root.attributes["mlflow.traceTag.approach"] = approach
            root.attributes["mlflow.traceTag.route"] = route
            yield root
    finally:
        if exporter is not None:
            root.outputs.setdefault("status", "error" if root.failed else "ok")
            root.attributes["mlflow.traceTag.outcome"] = root.outputs["status"]
            root.attributes["mlflow.traceTag.mlflow.traceName"] = root.name
            root.outputs["duration_ms"] = round((root.end - root.start) / 1e6, 3)
            exporter.submit(root)

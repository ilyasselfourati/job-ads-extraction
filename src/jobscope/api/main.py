"""Service local d'extraction pour une annonce à la fois."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from jobscope.api.demo import WebClient, read_posting
from jobscope.api.tracing import TraceExporter, WebCache, analysis_trace, step
from jobscope.api.usage import Usage
from jobscope.classical import ClassicalExtractor
from jobscope.extraction import Extractor
from jobscope.prompted_llm import (
    DEFAULT_CACHE_PATH,
    DEFAULT_MODEL,
    PROMPT_VERSION,
    PromptedLLMExtractor,
)
from jobscope.schema import HomeOfficePolicy, Posting, Seniority

api_key_header = APIKeyHeader(
    name="X-API-Key",
    scheme_name="JobScope",
    description="Utilisez uniquement votre clé JobScope. Ne saisissez jamais la clé OpenAI.",
    auto_error=False,
)


def require_api_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
    expected = os.getenv("JOBSCOPE_API_KEY", "")
    if not expected.strip() or expected in (
        os.getenv("OPENAI_API_KEY"),
        os.getenv("OPENAI_KEY"),
    ):
        raise HTTPException(503, "Clé JobScope non configurée côté serveur.")
    if not key or not compare_digest(key.encode(), expected.encode()):
        raise HTTPException(
            401,
            "Clé JobScope absente ou incorrecte.",
            headers={"WWW-Authenticate": "APIKey"},
        )


class ExtractRequest(Posting):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "intitule": "Développeur Python senior",
                    "description": "6 ans d'expérience. Poste sur site à Lyon.",
                    "approach": "classical",
                }
            ]
        },
    )
    intitule: str = Field(min_length=1, description="Intitulé du poste")
    description: str = Field(min_length=1, description="Texte de l'annonce")
    approach: Literal["classical", "prompted_llm", "both"] = Field(
        default="classical", description="Modèles locaux, LLM ou comparaison des deux."
    )


class Prediction(BaseModel):
    seniority: Seniority
    home_office_policy: HomeOfficePolicy
    duration_ms: float = Field(description="Durée de l'extraction en millisecondes.")

    def trace_result(self) -> dict[str, object]:
        return {
            "seniority": self.seniority.value,
            "home_office_policy": self.home_office_policy.value,
            "duration_ms": round(self.duration_ms, 3),
        }


class LLMPrediction(Prediction):
    cached: bool = Field(description="Réponse lue dans le cache sans appel au LLM.")


class ExtractResponse(BaseModel):
    classical: Prediction | None = None
    prompted_llm: LLMPrediction | None = None
    llm_error: str | None = None


def predict(extractor: Extractor, posting: Posting) -> Prediction:
    start = perf_counter()
    (result,) = extractor.extract([posting])
    if result.seniority is None or result.home_office_policy is None:
        raise ValueError("Prédiction incomplète")
    return Prediction(
        seniority=result.seniority,
        home_office_policy=result.home_office_policy,
        duration_ms=(perf_counter() - start) * 1000,
    )


def web_extractor(usage: Usage) -> PromptedLLMExtractor:
    return PromptedLLMExtractor(WebClient(usage), WebCache(DEFAULT_CACHE_PATH))


class LLMService:
    def __init__(self, usage: Usage) -> None:
        self.usage = usage
        self.extractor: PromptedLLMExtractor | None = None
        self.lock = Lock()

    def predict(self, posting: Posting) -> LLMPrediction:
        # Un seul worker : protéger ensemble l'initialisation, le cache JSON et le compteur.
        with self.lock:
            if self.extractor is None:
                try:
                    self.extractor = web_extractor(self.usage)
                except Exception as exc:
                    raise HTTPException(
                        503,
                        "LLM indisponible. Vérifiez la clé et le cache côté serveur.",
                    ) from exc
            before = self.extractor.api_calls
            try:
                result = predict(self.extractor, posting)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(502, "Échec du LLM ou réponse incomplète.") from exc
            return LLMPrediction(
                **result.model_dump(), cached=self.extractor.api_calls == before
            )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.classical = ClassicalExtractor.load(Path("models"))
    except (OSError, TypeError, ValueError, RuntimeError, EOFError) as exc:
        raise RuntimeError(
            "Chargement impossible. Vérifiez models/seniority.joblib, "
            "models/home_office_policy.joblib et la version de scikit-learn."
        ) from exc
    app.state.usage = Usage()
    app.state.llm = LLMService(app.state.usage)
    exporter = TraceExporter.from_env()
    app.state.traces = exporter
    try:
        yield
    finally:
        if exporter is not None:
            exporter.close()


app = FastAPI(
    title="JobScope",
    description=(
        "JobScope extrait le niveau d’expérience et le mode de travail d’une offre d’emploi."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid_request(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Ne pas renvoyer les valeurs reçues, y compris une éventuelle clé envoyée par erreur.
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Fournissez uniquement intitule et description (textes non vides) "
            "et, si besoin, approach (classical, prompted_llm ou both)."
        },
    )


@app.post(
    "/extract",
    tags=["Annonces"],
    summary="Extraire le niveau d'expérience et la politique de télétravail",
    dependencies=[Depends(require_api_key)],
    response_model_exclude_none=True,
    responses={
        401: {"description": "Clé JobScope absente ou incorrecte"},
        413: {"description": "Annonce trop longue pour le LLM"},
        422: {"description": "Annonce ou approche invalide"},
        429: {"description": "Plafond d’appels au LLM atteint"},
        500: {"description": "Échec du modèle classique"},
        502: {"description": "Échec de la prédiction LLM"},
        503: {
            "description": "Clé JobScope non configurée ou LLM indisponible côté serveur"
        },
    },
)
def extract(body: ExtractRequest, request: Request) -> ExtractResponse:
    """En mode **both**, si le LLM échoue, la réponse conserve la prédiction
    classique et précise la cause dans `llm_error`.
    """
    posting = Posting(intitule=body.intitule, description=body.description)
    return run_extraction(request, posting, body.approach, "/extract")


def run_extraction(
    request: Request,
    posting: Posting,
    approach: str,
    route: Literal["/extract", "/demo/analyze"],
) -> ExtractResponse:
    response = ExtractResponse()
    with analysis_trace(request.app.state.traces, route, approach) as root:
        if approach in ("classical", "both"):
            with step("classical.predict", "TOOL") as classic:
                classic.attributes["jobscope.model"] = "TF-IDF + LogisticRegression"
                try:
                    response.classical = predict(request.app.state.classical, posting)
                except Exception as exc:
                    raise HTTPException(
                        500, "Échec de la prédiction classique."
                    ) from exc
                classic.outputs = response.classical.trace_result()
                root.outputs["classical"] = classic.outputs
        if approach in ("prompted_llm", "both"):
            try:
                with step("prompted_llm", "CHAIN") as llm:
                    llm.attributes.update(
                        {
                            "jobscope.model": DEFAULT_MODEL,
                            "jobscope.prompt_version": PROMPT_VERSION,
                        }
                    )
                    prediction: LLMPrediction = request.app.state.llm.predict(posting)
                    response.prompted_llm = prediction
                    llm.outputs = prediction.trace_result()
                    llm.outputs["cached"] = prediction.cached
                    root.outputs["prompted_llm"] = llm.outputs
            except HTTPException as error:
                if approach == "prompted_llm":
                    raise
                response.llm_error = error.detail
                root.outputs.update(
                    status="degraded", llm_error=f"http_{error.status_code}"
                )
        return response


@app.post("/demo/analyze", include_in_schema=False, response_model_exclude_none=True)
def analyze(
    request: Request, posting: Annotated[Posting, Depends(read_posting)]
) -> ExtractResponse:
    if not request.client:
        raise HTTPException(503, "Adresse du visiteur indisponible.")
    request.app.state.usage.reserve_visit(request.client.host)
    return run_extraction(request, posting, "both", "/demo/analyze")


DIST = Path("frontend/dist")
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"))


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    if not (DIST / "index.html").is_file():
        raise HTTPException(
            503, "Compilez l’interface avec npm run build dans frontend."
        )
    return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})

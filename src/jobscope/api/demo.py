"""Entrée de la démo publique et limites des appels web au fournisseur."""

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jobscope.api.tracing import step
from jobscope.api.usage import Usage
from jobscope.prompted_llm import (
    DEFAULT_MODEL,
    PROMPT_VERSION,
    LLMLabels,
    OpenAILabelingClient,
    read_api_key,
)
from jobscope.schema import Posting


class WebClient:
    """Appelé par PromptedLLMExtractor uniquement en cas de défaut de cache."""

    model = DEFAULT_MODEL

    def __init__(self, usage: Usage) -> None:
        self.usage = usage
        self.client: OpenAILabelingClient | None = None

    def label(self, instructions: str, posting_text: str) -> LLMLabels | None:
        if len(posting_text.encode()) > 12_000:
            raise HTTPException(413, "Annonce trop longue pour le LLM.")
        if self.client is None:
            try:
                self.client = OpenAILabelingClient(
                    read_api_key(), self.model, max_output_tokens=256
                )
            except Exception as exc:
                raise HTTPException(
                    503, "Le LLM n’est pas configuré sur le serveur."
                ) from exc
        self.usage.reserve_call()
        # Le verrou de LLMService protège les compteurs cumulés. Un seul span
        # de type LLM porte les tokens, après le cache et la réservation.
        with step("openai.responses", "LLM") as span:
            span.attributes.update(
                {
                    "mlflow.llm.model": self.model,
                    "mlflow.llm.provider": "openai",
                    "jobscope.prompt_version": PROMPT_VERSION,
                }
            )
            before_in = self.client.input_tokens
            before_out = self.client.output_tokens
            labels = self.client.label(instructions, posting_text)
            incoming = self.client.input_tokens - before_in
            outgoing = self.client.output_tokens - before_out
            if incoming or outgoing:
                span.attributes["mlflow.chat.tokenUsage"] = {
                    "input_tokens": incoming,
                    "output_tokens": outgoing,
                    "total_tokens": incoming + outgoing,
                }
            if labels is None:
                span.failed = True
                span.outputs["error"] = "no_labels"
            else:
                span.outputs.update(
                    seniority=labels.seniority.value,
                    home_office_policy=labels.home_office_policy.value,
                )
            return labels


class DemoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=6000)

    def posting(self) -> Posting:
        title, _, rest = self.text.partition("\n")
        # Sans ligne de titre, garder tout le paragraphe en description.
        if not rest.strip() or len(title) > 160:
            return Posting(
                intitule=" ".join(self.text.split()[:10])[:160], description=self.text
            )
        return Posting(intitule=title.strip(), description=rest.strip())


async def read_posting(request: Request) -> Posting:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Ouvrez la démo sur JobScope.")
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        raise HTTPException(415, "Format de requête invalide.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 24_000:
            raise HTTPException(
                413, "L’annonce est trop longue. Raccourcissez le texte."
            )
        body.extend(chunk)
    try:
        return DemoRequest.model_validate_json(body).posting()
    except ValidationError as exc:
        raise HTTPException(
            422, "Saisissez une annonce de 1 à 6 000 caractères."
        ) from exc

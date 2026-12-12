# Spec — v1.2: Prompted LLM

> Builds on [`roadmap.md`](../roadmap.md): shared decisions (data, split, fields, metrics, code, tests) are not repeated here. Only what is specific to this version, or a deliberate exception to the roadmap, belongs below.

## Problem Statement

The classical baseline (v1.1.2) sets the bar at macro F1 0.639 (`seniority`) and 0.560 (`home_office_policy`). The project's central question is whether a large language model, with no training at all, beats it on the same 20 test postings, and at what cost.

## Solution

Approach B: one request per posting to a hosted LLM, with the annotation guide's rules as instructions and a Pydantic-constrained answer. It implements the `Extractor` interface, so it is scored by the same `jobscope.evaluation` harness as the baseline.

## Implementation Decisions

- **Scope**: `seniority` and `home_office_policy`, same as v1.1. `contract_type` stays `None`.
- **Approach**: OpenAI `gpt-6-luna` through the Responses API (`responses.parse`) with a structured output (`LLMLabels`: two enum fields). The model cannot return a value outside `schema.py`. Zero-shot: no examples in the prompt, only the rules of [`annotation-guide.md`](../../annotation-guide.md), rewritten for text-only input (the structured France Travail fields are not shown to the model, as for every approach).
- **Model choice**: a small, cheap model on prepaid credits (USD 5, auto-recharge off), so spending cannot exceed what was loaded.
- **Prompt tuning**: on the train split only (`--split train`). v1 → v2 added one rule (a minimum such as "5 ans minimum" counts as that number of years). The test split was run once, with v2.
- **Cache**: every answer is stored in `data/interim/llm_cache.json`, keyed by model + prompt version + prompt + posting. Re-running an evaluation is free and returns the same predictions. Changing the prompt requires bumping `PROMPT_VERSION`.
- **Failures**: a refusal or unparseable answer gives an empty `Extraction` (counted as an error by the evaluation) and is not cached.
- **Secrets**: the API key is read from `.env` (`OPENAI_API_KEY`, or `OPENAI_KEY`), never committed.
- **Code location**: `jobscope.prompted_llm` (`PromptedLLMExtractor`, `OpenAILabelingClient`, `ResponseCache`, `INSTRUCTIONS`); `python -m jobscope.evaluation --approach prompted_llm [--split train] [--model ...]`.

## Testing Decisions

Tests replace the API with a fake client (`LabelingClient` protocol): no network, no cost in CI. They check order of extractions, that the cache prevents a second paid call (including after reloading from disk), that the cache key depends on model and posting, that a failed answer is not cached, and the error message when the key is missing.

## Out of Scope

- Few-shot examples in the prompt, other models, batching or async calls: only if a later comparison needs them.
- `contract_type`, `salary_range`, `skills`: v2.
- MLflow tracking of LLM runs: v1.3.

## Further Notes

- With 20 test postings, one posting is worth several F1 points; the gain is large enough to be a real signal, but the exact figures are not precise.
- Some `junior` gold labels come from the structured `experienceExige` fallback (guide rule 5), which no text-only approach can see. They cap every approach's `seniority` score.

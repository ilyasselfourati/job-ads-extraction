# Spec — v1.3: MLflow run tracking

> Builds on [`roadmap.md`](../roadmap.md): shared decisions (data, split, fields, metrics, code, tests) are not repeated here. Only what is specific to this version, or a deliberate exception to the roadmap, belongs below.

## Problem Statement

Scores, hyperparameters and prompt versions live only in terminal output and hand-written reports. Comparing a new run with an old one means re-running it or digging through Markdown, and nothing records which prompt or which `C` produced a given score.

## Solution

Every training and every evaluation is logged as an MLflow run, for both approaches, in one local `jobscope` experiment. Runs are compared in the MLflow UI.

## Implementation Decisions

- **Scope**: classical training (`jobscope.train_baseline`) and every evaluation (`jobscope.evaluation`, both approaches, train or test split).
- **Storage**: local only. Runs in `mlflow.db` (SQLite), files in `mlartifacts/`, both at the project root and git-ignored. `MLFLOW_TRACKING_URI` overrides the store (e.g. a shared server later).
- **What a run holds**:
  - tags: `kind` (`training` / `evaluation`), `approach`, `split` or `target`;
  - params: chosen hyperparameters (classical) or model + prompt version (LLM);
  - metrics: macro F1 and per-class F1 per field; CV mean/std and dummy scores for training; API calls, failures and tokens for the LLM;
  - artifacts: the `.joblib` model (training), the prompt text `prompt.txt` (LLM evaluation).
- **How approaches describe themselves**: an optional `Describable` protocol (`run_info() -> RunInfo`) in `jobscope.extraction`, implemented by `ClassicalExtractor` and `PromptedLLMExtractor`. The evaluation stays approach-agnostic: an extractor without `run_info()` is still evaluated and logged, with scores only.
- **On by default**: both CLIs log a run unless `--no-track` is passed. Library functions (`run_baseline`, `evaluate_extractor`) never log, so tests and notebooks have no side effects.
- **Code location**: `jobscope.tracking` (`configure`, `log_run`, `log_evaluation`, `results_to_metrics`); `cmds/mlflow_ui.sh` opens the UI.

## Testing Decisions

Tests point MLflow at a throw-away SQLite file in `tmp_path` and read the run back with `MlflowClient`: params, metrics, tags, experiment and artifacts. `run_info()` is tested for both extractors with no MLflow involved.

## Out of Scope

- Model registry, remote tracking server, autologging.
- Logging the LLM's individual answers (they are already in `data/interim/llm_cache.json`).

## Further Notes

- An LLM evaluation served from the cache logs `api_calls = 0` and zero tokens: the metric is what that run cost, not what the first run cost.

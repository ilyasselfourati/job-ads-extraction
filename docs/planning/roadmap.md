# JobScope — Roadmap and shared decisions

> The one document every version spec builds on. A version's `spec.md` describes only what is specific to that version; anything that holds across versions lives here, so it is written once and not copied.

## Vision

JobScope asks one question: **when is a large language model actually worth it for structured extraction from French job postings, and when is a linear model on TF-IDF features the better call?**

It answers it by building the same extraction several ways and comparing them on the same data, along several axes: macro F1, latency, cost, and how much labeled data each approach needs.

## Versioning convention

The project grows in small, independently shippable versions (`v1.1` → `v1.2` → … → `v2`). Each version adds one thing on top of the previous one. A version is done when its tickets are merged and its report is written.

## Versions

| Version | Scope | Status | Folder |
|---|---|---|---|
| v1.1 | Classical ML baseline: TF-IDF + `LogisticRegression` on `seniority` and `home_office_policy` | ✅ Done | [`v1.1-classical-baseline/`](v1.1-classical-baseline/) — [report](../reports/v1.1-classical-baseline.md) |
| v1.1.1 | Clean-up: wrap vectorizer + classifier in a sklearn `Pipeline` so CV scores are not optimistic; widen the `C` grid | ✅ Done | [report, v1.1.1 section](../reports/v1.1-classical-baseline.md#v111-update-leak-free-cross-validation) |
| v1.1.2 | Foundations: labels validated against `schema.py`, train/test split moved from a notebook into `jobscope.dataset`, joint `GridSearchCV`, common `Extractor` interface and evaluation harness for all approaches | ✅ Done | [report, v1.1.2 section](../reports/v1.1-classical-baseline.md#v112-update-joint-hyperparameter-search) |
| v1.2 | Prompted LLM on the same two fields, output validated with Pydantic, compared to the v1.1 baseline | ✅ Done | [`v1.2-prompted-llm/`](v1.2-prompted-llm/) — [report](../reports/v1.2-prompted-llm.md) |
| v1.3 | MLflow run tracking for both approaches | ✅ Done | [`v1.3-mlflow/`](v1.3-mlflow/) — [report](../reports/v1.3-mlflow.md) |
| v1.x | FastAPI service + Docker | ⬜ Next | — |
| v2 | `salary_range` extraction, `skills` CRF extraction, human-ceiling re-annotation study, revisit `contract_type` | ⬜ To plan | — |
| later | LoRA fine-tuned small LLM, drift monitoring, MCP server | ⬜ Not scoped | — |

Order change (2026-12-09): the prompted LLM moved up to v1.2, ahead of MLflow and deployment. Comparing an LLM to the classical baseline is the project's central question, and v1.1 already provides everything a fair comparison needs (same fields, same test set, same metric).

## Shared decisions

These apply to every version unless its spec says otherwise, with a reason.

### Data

- **Source**: 100 French job postings from the France Travail API, annotated by hand following [`annotation-guide.md`](../annotation-guide.md). Stored in `data/interim/annotated_data.csv`.
- **Loading**: always through `jobscope.dataset.load_labeled_postings`, which rejects any label not listed in `schema.py`.
- **Split**: one fixed 80/20 `train.csv`/`test.csv` split, stratified jointly on `seniority` × `home_office_policy`, `random_state=42`, produced by `python -m jobscope.dataset`. **Every approach is evaluated on the same 20 test postings**, so differences between approaches come from the method, not the data.
- **The test set is never used for choosing anything** (hyperparameters, prompts, examples in a prompt). It is only used for the final score.

### Target fields

| Field | Used since | Practical classes | Known limitation |
|---|---|---|---|
| `seniority` | v1.1 | `junior`, `confirme`, `senior`, `lead` | no `stage` example; the single `manager` example is merged into `confirme` |
| `home_office_policy` | v1.1 | `on_site`, `hybrid` | no `remote` example |
| `contract_type` | excluded | — | 99/100 are `cdi`: nothing to learn; revisit in v2 if the data gets more diverse |
| `salary_range`, `skills` | v2 | — | deferred |

These limitations are accepted, not bugs. Every report should restate them.

### Metrics

- **Headline metric**: macro F1 per field, so rare classes count as much as the dominant one.
- **Detail**: per-class F1 and the confusion matrix.
- **Reference point**: a `DummyClassifier` (most frequent class) on the same test set. The classical baseline scores (`seniority` 0.639, `home_office_policy` 0.560, since v1.1.2) were the bar the prompted LLM had to clear; since v1.2 the best scores are the LLM's (`seniority` 0.909, `home_office_policy` 1.000).

### Code

- Reusable logic lives in importable modules under `src/jobscope/`. Notebooks are for exploration only and are not the deliverable.
- **Every approach implements the `Extractor` interface** (`jobscope.extraction`): a list of `Posting` in, one `Extraction` per posting out, both defined in `schema.py`. Evaluation (`jobscope.evaluation`) and the future backend only talk to that interface, so approaches can be swapped without touching them. Fields an approach cannot predict stay `None`.
- An approach is scored with `python -m jobscope.evaluation --approach <name>`, on the shared test set.
- Trained artifacts are persisted (e.g. with `joblib`) so later versions can load them instead of retraining.
- Every training and evaluation run from the command line is logged to MLflow (`jobscope.tracking`, local `mlflow.db`; `--no-track` to skip). Compare runs with `bash cmds/mlflow_ui.sh`.

### Tests

- Tests call a module's **public functions** on small, deterministic fixture data and check the shape, keys and value ranges of the output. They do not test sklearn's (or an LLM's) internals.
- Whether a model is *good* is measured in the report, not asserted in a test.
- Examples to follow: `tests/test_cleaning.py`, `tests/test_training.py`.

### Planning workflow

See [`README.md`](README.md) in this folder.

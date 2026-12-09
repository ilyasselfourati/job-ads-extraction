# Spec — v1.1: Classical ML Baseline

> Synthesized from the planning discussion on 2026-11-06/07. Status: ✅ done — results in [`docs/reports/v1.1-classical-baseline.md`](../../reports/v1.1-classical-baseline.md).
>
> Builds on [`roadmap.md`](../roadmap.md). Decisions that turned out to apply to every version (data, split, target fields, metrics, code location, tests) were moved there; this spec keeps only what is specific to v1.1.

## Problem Statement

The original JobScope plan asked one small, hand-annotated dataset (100 labeled postings) to support five extraction fields — three classification fields, one nested extraction field (`salary_range`), and one open-vocabulary span-extraction field (`skills`) — compared across three separate modeling approaches. That's too much complexity and not enough data for a first version of a personal learning project: most effort would go into fighting noisy metrics and annotation edge cases rather than learning ML and deployment.

Digging into the actual label distribution also surfaced a second, independent problem: one of the three classification fields, `contract_type`, has almost no signal to learn from (99 of 100 examples are `cdi`).

## Solution

Ship a deliberately small first version, and grow it in clearly named steps rather than building everything at once (the full version list is in [`roadmap.md`](../roadmap.md#versions)).

**v1.1** (this spec): a classical ML baseline — TF-IDF features + a `LogisticRegression` classifier — for the two fields that actually have class diversity: `seniority` and `home_office_policy`. `contract_type` is dropped. `salary_range` and `skills` are deferred.

## Implementation Decisions

- **Scope**: v1.1 targets exactly two fields — `seniority` and `home_office_policy`. Classes, exclusions (`contract_type`) and known limitations are listed in [`roadmap.md`](../roadmap.md#target-fields).
- **Data**: reuse the existing 100 annotated postings. No new scraping or annotation for v1.1.
- **Train/test split**: regenerate `train.csv`/`test.csv` with a **joint stratification key** combining `seniority` and `home_office_policy` — the current split only stratifies on `seniority`, which was fine when it was the only confirmed target but leaves `home_office_policy`'s minority class (`hybrid`) under-controlled in a 20-row test set. Before building the joint key, replace the single `manager` value with the majority `seniority` class (same merge rule already implemented in `split_train_test.ipynb`, via `replace_column_with_less_than_1_occurrence`), since a class with one member breaks stratification. Keep the existing 80/20 ratio and `random_state=42` convention.
- **Feature pipeline**: TF-IDF vectorization on `intitule` and `description` — the only usable text columns (the cleaned data has no other categorical/engineered features). Fit on train only. Whether both target fields share one vectorizer or each gets its own `max_features` is **not assumed** — run the same cross-validation sweep independently per target and compare; only share the vectorizer if the sweep actually agrees.
- **Model**: `LogisticRegression`, one instance per target field. No comparison against other algorithms in v1.1 (that's a later exercise, not this one).
- **Hyperparameter tuning**: `C` and `class_weight` (including `'balanced'` as a candidate, given how skewed both targets are) tuned via the same method already validated for `max_features` — `StratifiedKFold` cross-validation on train only (no separate validation split, per the existing "too little data for a val set" reasoning), selected using the "best mean CV score minus one standard deviation" rule rather than raw argmax.
- **Baseline comparator and metrics**: `DummyClassifier` reference, macro F1 headline, per-class F1 — see [`roadmap.md`](../roadmap.md#metrics).
- **Artifacts**: persist the fitted vectorizer(s) and both trained classifiers via `joblib`, so later versions have something to load instead of retraining.
- **Code location**: an importable module under `src/jobscope` (see [`roadmap.md`](../roadmap.md#code)). The exploratory notebook (`tf_idf_vectorizer.ipynb`) stays as the record of how `max_features` was first investigated — it is not the deliverable.
- **Proposed seam** (pending confirmation before implementation): one module exposing three public functions — `prepare_features(train_df, test_df)`, `train_classifier(X_train, y_train, target)`, `evaluate(model, X_test, y_test)` — reused for both the real classifier and the dummy baseline. One seam, not one per concern.

## Testing Decisions

- Follows the shared test conventions in [`roadmap.md`](../roadmap.md#tests).
- Fixtures cover both a majority and a minority class; asserts check e.g. that the metrics dict has the expected keys and that macro F1 is a float in `[0, 1]`.
- New fixtures are small synthetic labeled rows, since `tests/fixtures/job_posting_*.json` are schema-validation fixtures, not labeled training data.

## Out of Scope

- `contract_type` modeling — no real signal in the current data (deferred to v2, contingent on more diverse data).
- `salary_range` extraction and `skills` CRF extraction (both v2).
- Human-ceiling re-annotation study (v2).
- Prompted LLM approach (v1.2).
- MLflow experiment tracking (v1.3).
- FastAPI/Docker deployment (v1.x).
- Comparing multiple classical algorithms (e.g. `LinearSVC`), and the fine-tuned LLM — later.
- Publishing this spec, user stories, or tickets to the GitHub issue tracker — intentionally left to be written by hand, as a project-planning exercise.

## Further Notes

- Known follow-up found while writing the report: the vectorizer is fitted before cross-validation, so CV scores are slightly optimistic. Fixed in v1.1.1 by wrapping vectorizer + classifier in a sklearn `Pipeline` (see [`roadmap.md`](../roadmap.md#versions)).

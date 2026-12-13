# Planning

How each JobScope version is planned, built and closed.

## Files

| File | What it holds |
|---|---|
| [`roadmap.md`](roadmap.md) | Vision, list of versions with their status, and the decisions shared by all versions (data, fields, metrics, code, tests) |
| [`templates/`](templates/) | Empty `spec.md`, `tickets.md` and `sprint-log.md` to copy when starting a version |
| `vX.Y-<name>/` | One folder per version: its `spec.md`, `tickets.md` and `sprint-log.md` |
| [`../reports/`](../reports/) | One results report per version |

## Workflow for a new version

1. **Spec**: copy `templates/` into a new `vX.Y-<name>/` folder and write `spec.md`. Write only what is specific to this version; link to `roadmap.md` for the rest.
2. **Tickets**: split the spec into thin end-to-end tickets in `tickets.md`, in dependency order.
3. **Sprints**: one ticket per sprint, tracked in `sprint-log.md` (planning notes, review, retro). One branch and one PR per ticket.
4. **Report**: write `docs/reports/vX.Y-<name>.md` with the results against the previous best.
5. **Close**: set the version to ✅ in `roadmap.md` and in the README's roadmap table.

These files are local planning documents, written by hand as practice. They are not published to the GitHub issue tracker.

## Versions

| Version | Folder |
|---|---|
| v1.1 — Classical ML baseline | [`v1.1-classical-baseline/`](v1.1-classical-baseline/) |
| v1.2 — Prompted LLM | [`v1.2-prompted-llm/`](v1.2-prompted-llm/) |
| v1.3 — MLflow run tracking | [`v1.3-mlflow/`](v1.3-mlflow/) |

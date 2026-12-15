#!/usr/bin/env bash
# Ouvre l'interface MLflow pour comparer les runs (entrainements et evaluations).
# Puis va sur http://127.0.0.1:5000 dans ton navigateur. Ctrl+C pour arreter.
set -euo pipefail

cd "$(dirname "$0")/.."

uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

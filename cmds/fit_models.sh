#!/usr/bin/env bash
# Reentraine les modeles classiques (seniority et home_office_policy)
# et les sauvegarde dans models/.
set -euo pipefail

cd "$(dirname "$0")/.."

for target in seniority home_office_policy; do
    echo "=== Entrainement : $target"
    uv run python -m jobscope.train_baseline --target "$target"
    echo
done

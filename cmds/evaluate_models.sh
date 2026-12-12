#!/usr/bin/env bash
# Evalue les modeles sauvegardes dans models/ sur le jeu de test.
set -euo pipefail

cd "$(dirname "$0")/.."

uv run python -m jobscope.evaluation --approach classical

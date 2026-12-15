#!/usr/bin/env bash
# Evalue le LLM (gpt-6-luna) sur le jeu de test. Les offres deja vues sont lues dans le
# cache (data/interim/llm_cache.json) : seules les nouvelles coutent des credits OpenAI.
set -euo pipefail

cd "$(dirname "$0")/.."

uv run python -m jobscope.evaluation --approach prompted_llm

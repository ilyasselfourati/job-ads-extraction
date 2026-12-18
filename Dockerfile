# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Étape 1 : compiler la page React. Node n'est utile qu'ici ; il ne sera pas
# dans l'image finale, seul le dossier frontend/dist en sortira.
# ---------------------------------------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /build/frontend
# Les fichiers de dépendances d'abord : tant qu'ils ne changent pas, Docker
# réutilise la couche `npm ci` en cache, même si le code React change.
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# Étape 2 : l'image servie. Python + dépendances + code + page compilée.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime
# Récupérer le binaire uv depuis son image officielle, à la même version qu'en local.
COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /bin/uv

# UV_COMPILE_BYTECODE : précompiler les .pyc au build, démarrage plus rapide.
# UV_LINK_MODE=copy : pas de liens vers un cache qui n'existe plus à l'exécution.
# PYTHONUNBUFFERED : les logs sortent tout de suite (docker logs).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
# Même astuce de cache qu'en étape 1 : d'abord les dépendances seules
# (--no-install-project), puis le code, puis le projet lui-même.
# Pas de --extra dev : ni pytest, ni mypy, ni ruff en production.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY src/ ./src/
RUN uv sync --locked

# Le code lit des chemins relatifs à /app : models/, frontend/dist/, data/interim/.
COPY models/ ./models/
COPY --from=frontend /build/frontend/dist ./frontend/dist

# Ne pas tourner en root : un utilisateur sans droits, propriétaire de data/
# uniquement (compteurs SQLite et cache LLM, à monter en volume en production).
RUN useradd --create-home --uid 1000 jobscope \
    && mkdir -p data/interim \
    && chown -R jobscope data
USER jobscope

EXPOSE 8000

# TODO(human): la commande de démarrage du serveur (instruction CMD).

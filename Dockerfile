
FROM node:22-slim AS frontend
WORKDIR /build/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY src/ ./src/
RUN uv sync --locked

COPY models/ ./models/
COPY --from=frontend /build/frontend/dist ./frontend/dist

COPY entrypoint.sh /app/entrypoint.sh

RUN useradd --create-home --uid 1000 jobscope \
    && mkdir -p data/interim data/mlartifacts \
    && chown -R jobscope data
USER jobscope

EXPOSE 8000 5000

CMD ["sh", "/app/entrypoint.sh"]

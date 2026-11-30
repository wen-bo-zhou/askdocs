# syntax=docker/dockerfile:1

# ---- Build stage: resolve dependencies into a venv with uv ----
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install dependencies first (cached until pyproject/uv.lock change).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev --extra postgres

# Then the project itself.
COPY src ./src
COPY migrations ./migrations
COPY scripts ./scripts
COPY alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra postgres

# ---- Runtime stage: slim image, no uv, no build tools ----
FROM python:3.12-slim-bookworm

RUN groupadd --system askdocs && useradd --system --gid askdocs askdocs
WORKDIR /app

COPY --from=builder --chown=askdocs:askdocs /app/.venv /app/.venv
COPY --from=builder --chown=askdocs:askdocs /app/src /app/src
COPY --from=builder --chown=askdocs:askdocs /app/migrations /app/migrations
COPY --from=builder --chown=askdocs:askdocs /app/scripts /app/scripts
COPY --from=builder --chown=askdocs:askdocs /app/alembic.ini /app/alembic.ini

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ASKDOCS_HOST=0.0.0.0 \
    ASKDOCS_PORT=8000 \
    ASKDOCS_STORAGE_DIR=/data/storage

USER askdocs
EXPOSE 8000

# Default command runs the API; the worker service overrides `command`.
# Migrations run as a separate compose step so N replicas never race them.
CMD ["python", "-m", "uvicorn", "askdocs.main:app", "--host", "0.0.0.0", "--port", "8000"]

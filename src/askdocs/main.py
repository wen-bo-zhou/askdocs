"""FastAPI application factory and health endpoints.

Run locally with:

    uv run uvicorn askdocs.main:app --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from askdocs.api import api_router
from askdocs.config import Settings, get_settings
from askdocs.db import Database
from askdocs.logging import configure_logging
from askdocs.observability import (
    MetricsRegistry,
    RateLimiter,
    RequestContextMiddleware,
)
from askdocs.providers import (
    build_embedding_provider,
    build_llm_provider,
    build_reranker_provider,
)
from askdocs.storage import LocalFileStorage

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: str


class ReadinessResponse(BaseModel):
    status: str
    checks: dict[str, str]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    database = Database(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "application started",
            extra={"app": settings.app_name, "environment": settings.environment},
        )
        yield
        database.dispose()

    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)
    app.state.settings = settings
    app.state.db = database
    app.state.storage = LocalFileStorage(settings.storage_dir)
    app.state.embedder = build_embedding_provider(settings)
    app.state.reranker = build_reranker_provider(settings)
    app.state.llm = build_llm_provider(settings)
    app.state.metrics = MetricsRegistry()
    app.state.rate_limiter = RateLimiter()
    app.include_router(api_router, prefix="/api/v1")

    # Added before CORS so CORS runs first (Starlette stacks middleware in
    # reverse add order): throttled/error responses still carry CORS headers.
    app.add_middleware(
        RequestContextMiddleware,
        settings=settings,
        metrics=app.state.metrics,
        rate_limiter=app.state.rate_limiter,
    )

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        """Liveness probe: the process is up and serving requests."""
        return HealthResponse(status="ok")

    @app.get("/readyz", response_model=ReadinessResponse)
    async def readyz() -> ReadinessResponse:
        """Readiness probe: dependencies required to serve traffic are usable."""
        checks = {"config": "ok"}
        try:
            database.check()
            checks["database"] = "ok"
        except Exception:
            logger.exception("readiness check failed", extra={"check": "database"})
            checks["database"] = "error"
            return ReadinessResponse(status="error", checks=checks)
        return ReadinessResponse(status="ok", checks=checks)

    @app.get("/metrics")
    async def metrics() -> Response:
        """Prometheus text exposition of request/retrieval/model/job metrics.

        Kept outside ``/api/v1`` and unauthenticated like the probes: in a
        real deployment this path is scraped on the internal network and
        blocked at the ingress (see README, Deployment).
        """
        return Response(
            content=app.state.metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app


app = create_app()

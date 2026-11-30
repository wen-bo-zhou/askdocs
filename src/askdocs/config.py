"""Application configuration loaded from environment variables.

Settings are validated at startup so misconfiguration fails fast instead of
surfacing as runtime errors deep in a request handler. Every field can be
overridden with an ``ASKDOCS_``-prefixed environment variable, e.g.
``ASKDOCS_LOG_LEVEL=debug``.
"""

from functools import lru_cache
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Only ever acceptable outside production; a production deploy that forgets to
# set ASKDOCS_SECRET_KEY must fail at startup, not silently sign tokens with it.
_DEV_SECRET_KEY = "askdocs-dev-secret-key-not-for-production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASKDOCS_", env_file=".env", extra="ignore")

    app_name: str = "AskDocs"
    version: str = "0.1.0"
    environment: str = Field(default="local", pattern="^(local|test|staging|production)$")
    debug: bool = False

    host: str = "127.0.0.1"
    port: int = 8000

    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    log_json: bool = True

    # Local-dev default is SQLite; production overrides with a PostgreSQL URL.
    database_url: str = "sqlite:///./askdocs.db"

    # Uploaded documents are stored on the local filesystem below this root
    # (production can mount shared storage at the same path).
    storage_dir: str = ".data/storage"
    # Per-upload size ceiling; anything larger is rejected with 413.
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    # Per-knowledge-base document quota; uploads beyond it are rejected with
    # 409 so one tenant cannot fill the storage volume.
    max_documents_per_kb: int = Field(default=500, gt=0)

    # Fixed-window rate limiting (S11). The "auth" bucket (login/register)
    # is deliberately stricter than the general API bucket to slow
    # credential-stuffing; both are keyed by client address. Multi-process
    # deployments swap the in-process limiter for a Redis-backed one.
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=120, gt=0)
    auth_rate_limit_requests: int = Field(default=10, gt=0)
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)

    # Structure-aware chunking (S06). Sizes are characters, not tokens; the
    # overlap carries context across chunk boundaries within a section.
    chunk_size: int = Field(default=1200, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # Embedding provider (S07). "fake" is deterministic and needs no network
    # or API keys; production registers HTTP-backed providers behind the same
    # EmbeddingProvider interface (askdocs.providers.build_embedding_provider).
    embedding_provider: str = "fake"
    embedding_dimension: int = Field(default=256, gt=0)

    # Reranker (S08): re-scores the RRF-fused retrieval candidates. "fake" is
    # a deterministic lexical-overlap scorer (see askdocs.providers).
    rerank_provider: str = "fake"

    # Answer LLM (S09). "fake" is deterministic and scriptable; production
    # registers chat-model adapters behind the LLMProvider interface.
    llm_provider: str = "fake"
    # Retrieval depth for chat answers.
    chat_top_k: int = Field(default=5, ge=1, le=50)
    # Evidence gate: when the best candidate's final score (reranker score
    # when a reranker runs) falls below this, the assistant refuses instead
    # of answering from weak evidence. The fake reranker scores lexical
    # overlap in [0, 1], so 0.1 means "at least some real term overlap".
    chat_min_evidence_score: float = Field(default=0.1, ge=0)

    # Database-backed job worker (local dev runs without Redis; production
    # keeps the jobs table as the idempotency/audit record under Celery).
    # A RUNNING job whose lock is older than this is reclaimed as orphaned.
    job_lock_timeout_seconds: int = Field(default=300, gt=0)
    # Retry backoff: base * 2^(attempt-1), capped at max.
    job_backoff_base_seconds: float = Field(default=30.0, gt=0)
    job_backoff_max_seconds: float = Field(default=3600.0, gt=0)
    worker_poll_interval_seconds: float = Field(default=2.0, gt=0)

    # Comma-separated list in the environment, e.g. ASKDOCS_CORS_ORIGINS="https://a,https://b"
    cors_origins: str = ""

    # JWT signing. The default key is fine for local dev only; production must
    # provide a real secret via ASKDOCS_SECRET_KEY (enforced below).
    secret_key: str = _DEV_SECRET_KEY
    jwt_algorithm: str = Field(default="HS256", pattern="^HS(256|384|512)$")
    access_token_ttl_minutes: int = Field(default=60, gt=0)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @model_validator(mode="after")
    def _require_real_secret_in_production(self) -> Self:
        if self.environment == "production":
            if self.secret_key == _DEV_SECRET_KEY:
                msg = "ASKDOCS_SECRET_KEY must be set to a real secret in production"
                raise ValueError(msg)
            if len(self.secret_key) < 32:
                msg = "ASKDOCS_SECRET_KEY must be at least 32 characters in production"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _chunk_overlap_fits_in_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            msg = (
                f"ASKDOCS_CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller "
                f"than ASKDOCS_CHUNK_SIZE ({self.chunk_size})"
            )
            raise ValueError(msg)
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Database-backed job worker: claim, execute, retry with backoff.

``process_next_job`` is the single unit of work: it claims one runnable job
(see ``JobRepository.claim_next`` for pending-due and crash-recovery
semantics), dispatches to the handler registered for the job's type, and
records the outcome. Failures retry with exponential backoff until
``max_attempts`` is exhausted, at which point the job dead-letters as
FAILED; handlers can raise ``PermanentJobError`` to skip retries for
errors that can never succeed (bad payload, missing target row).

Run locally (no Redis/Docker needed) with:

    uv run python -m askdocs.worker            # poll forever
    uv run python -m askdocs.worker --once     # drain runnable jobs, then exit

Production direction: the handlers and the ``jobs`` table are the stable
surface. A Celery/Redis deployment (S12) registers the same handler
functions as Celery tasks — the table stays as the idempotency and audit
record, while Redis takes over transport and scheduling.
"""

import argparse
import logging
import os
import socket
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from askdocs.config import get_settings
from askdocs.db import Database
from askdocs.logging import configure_logging
from askdocs.models import Job, JobStatus, utcnow
from askdocs.observability import MetricsRegistry, bind_trace_id, reset_trace_id
from askdocs.repositories.jobs import DEFAULT_LOCK_TIMEOUT, JobRepository

logger = logging.getLogger(__name__)

# A handler receives the worker's session and the claimed job, and returns an
# optional JSON-serializable result stored on the job. Handlers must be
# idempotent: at-least-once delivery means a job can run again after a crash.
JobHandler = Callable[[Session, Job], "dict[str, Any] | None"]


class PermanentJobError(Exception):
    """Raise from a handler to fail the job immediately, skipping retries."""


def backoff_delay(attempts: int, *, base_seconds: float, max_seconds: float) -> timedelta:
    """Exponential backoff after attempt N: base, 2·base, 4·base, ... capped."""
    exponent = max(attempts - 1, 0)
    return timedelta(seconds=min(max_seconds, base_seconds * (2**exponent)))


def process_next_job(
    session: Session,
    *,
    handlers: Mapping[str, JobHandler],
    worker_id: str,
    now: datetime | None = None,
    lock_timeout: timedelta = DEFAULT_LOCK_TIMEOUT,
    backoff_base_seconds: float = 30.0,
    backoff_max_seconds: float = 3600.0,
    metrics: MetricsRegistry | None = None,
) -> Job | None:
    """Claim and execute one job; returns it, or None when nothing is runnable.

    The handler runs inside the caller's transaction: its side effects and the
    job's final state commit (or roll back) together, so a handler crash can
    never leave half-applied effects with a SUCCEEDED job.

    If the job payload carries a ``trace_id`` (stamped by the enqueueing
    request), it is bound for the duration of the job so every log record the
    handler emits joins the originating request's trace.
    """
    now = now or utcnow()
    jobs = JobRepository(session)
    job = jobs.claim_next(worker_id=worker_id, now=now, lock_timeout=lock_timeout)
    if job is None:
        return None

    trace_id = job.payload.get("trace_id") if isinstance(job.payload, dict) else None
    trace_token = bind_trace_id(trace_id) if isinstance(trace_id, str) else None
    try:
        return _execute(
            session,
            jobs,
            job,
            handlers=handlers,
            worker_id=worker_id,
            now=now,
            backoff_base_seconds=backoff_base_seconds,
            backoff_max_seconds=backoff_max_seconds,
            metrics=metrics,
        )
    finally:
        if trace_token is not None:
            reset_trace_id(trace_token)


def _execute(
    session: Session,
    jobs: JobRepository,
    job: Job,
    *,
    handlers: Mapping[str, JobHandler],
    worker_id: str,
    now: datetime,
    backoff_base_seconds: float,
    backoff_max_seconds: float,
    metrics: MetricsRegistry | None,
) -> Job:
    log_context = {
        "job_id": str(job.id),
        "job_type": job.type,
        "attempts": job.attempts,
        "worker_id": worker_id,
    }
    handler = handlers.get(job.type)
    if handler is None:
        jobs.mark_failed(
            job, error=f"no handler registered for job type '{job.type}'", retry=False
        )
        if metrics is not None:
            metrics.increment("askdocs_job_failures_total", job_type=job.type)
        logger.error("job failed: unknown type", extra=log_context)
        return job

    try:
        result = handler(session, job)
    except PermanentJobError as exc:
        jobs.mark_failed(job, error=str(exc), retry=False)
        if metrics is not None:
            metrics.increment("askdocs_job_failures_total", job_type=job.type)
        logger.warning("job failed permanently", extra={**log_context, "error": str(exc)})
    except Exception as exc:
        delay = backoff_delay(
            job.attempts, base_seconds=backoff_base_seconds, max_seconds=backoff_max_seconds
        )
        jobs.mark_failed(
            job, error=f"{type(exc).__name__}: {exc}", retry=True, run_at=now + delay
        )
        if metrics is not None:
            metrics.increment("askdocs_job_failures_total", job_type=job.type)
        if job.status == JobStatus.FAILED:
            logger.error("job dead-lettered after final attempt", extra=log_context)
        else:
            logger.warning(
                "job attempt failed, retry scheduled",
                extra={**log_context, "retry_in_seconds": delay.total_seconds()},
            )
        logger.debug("job failure traceback", exc_info=True)
    else:
        jobs.mark_succeeded(job, result=result)
        logger.info("job succeeded", extra=log_context)
    return job


def run_worker(
    database: Database,
    *,
    handlers: Mapping[str, JobHandler],
    worker_id: str,
    poll_interval_seconds: float,
    lock_timeout: timedelta = DEFAULT_LOCK_TIMEOUT,
    backoff_base_seconds: float = 30.0,
    backoff_max_seconds: float = 3600.0,
    once: bool = False,
    metrics: MetricsRegistry | None = None,
) -> int:
    """Process jobs until interrupted; with ``once``, drain the queue and return.

    Each job runs in its own transaction so one poisoned job cannot roll back
    a previous job's committed work. Returns the number of jobs processed.
    """
    processed = 0
    while True:
        with database.session_scope() as session:
            job = process_next_job(
                session,
                handlers=handlers,
                worker_id=worker_id,
                lock_timeout=lock_timeout,
                backoff_base_seconds=backoff_base_seconds,
                backoff_max_seconds=backoff_max_seconds,
                metrics=metrics,
            )
        if job is None:
            if once:
                return processed
            time.sleep(poll_interval_seconds)
            continue
        processed += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.worker",
        description="Database-backed job worker (local dev; no Redis required).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="drain currently runnable jobs, then exit instead of polling",
    )
    parser.add_argument(
        "--worker-id",
        default=f"{socket.gethostname()}:{os.getpid()}",
        help="lock owner recorded on claimed jobs (default: hostname:pid)",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    database = Database(settings.database_url)
    from askdocs.chunking import ChunkingConfig
    from askdocs.ingestion import default_handlers
    from askdocs.providers import build_embedding_provider
    from askdocs.storage import LocalFileStorage

    handlers = default_handlers(
        storage=LocalFileStorage(settings.storage_dir),
        chunking_config=ChunkingConfig(
            chunk_size=settings.chunk_size, overlap=settings.chunk_overlap
        ),
        embedding_provider=build_embedding_provider(settings),
    )
    logger.info("worker started", extra={"worker_id": args.worker_id, "once": args.once})
    try:
        processed = run_worker(
            database,
            handlers=handlers,
            worker_id=args.worker_id,
            poll_interval_seconds=settings.worker_poll_interval_seconds,
            lock_timeout=timedelta(seconds=settings.job_lock_timeout_seconds),
            backoff_base_seconds=settings.job_backoff_base_seconds,
            backoff_max_seconds=settings.job_backoff_max_seconds,
            once=args.once,
            metrics=MetricsRegistry(),
        )
    except KeyboardInterrupt:
        logger.info("worker interrupted, shutting down")
        return 0
    finally:
        database.dispose()
    logger.info("worker finished", extra={"processed": processed})
    return 0


if __name__ == "__main__":
    # Delegate to the canonically imported module: executed as ``__main__``
    # this file would be a second copy of ``askdocs.worker``, and its
    # ``PermanentJobError`` would be a different class object than the one
    # handlers raise — permanent failures would silently retry instead.
    from askdocs.worker import main as canonical_main

    raise SystemExit(canonical_main())

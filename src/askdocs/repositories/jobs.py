"""Repository for the database-backed job queue.

Persistence primitives only; the worker loop that calls them lives in
``askdocs.worker``. The claim query targets both dialects: PostgreSQL gets
``FOR UPDATE SKIP LOCKED`` so concurrent workers never pick the same row,
while the single-process local SQLite worker simply omits the locking clause.
"""

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select

from askdocs.models import Job, JobStatus, utcnow
from askdocs.repositories.base import Repository

# How long a RUNNING job may hold its lock before it is considered orphaned
# (its worker crashed mid-attempt) and becomes claimable by another worker.
DEFAULT_LOCK_TIMEOUT = timedelta(minutes=5)


class JobRepository(Repository[Job]):
    model = Job

    def enqueue(
        self,
        *,
        type: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
        run_at: datetime | None = None,
    ) -> Job:
        """Idempotent enqueue: an existing job with the same key is returned
        as-is instead of creating duplicate work."""
        existing = self.get_by_idempotency_key(idempotency_key)
        if existing is not None:
            return existing
        return self.add(
            Job(
                type=type,
                idempotency_key=idempotency_key,
                payload=payload or {},
                max_attempts=max_attempts,
                run_at=run_at,
            )
        )

    def get_by_idempotency_key(self, idempotency_key: str) -> Job | None:
        stmt = select(Job).where(Job.idempotency_key == idempotency_key)
        return self.session.scalar(stmt)

    def claim_next(
        self,
        *,
        worker_id: str = "worker-local",
        now: datetime | None = None,
        lock_timeout: timedelta = DEFAULT_LOCK_TIMEOUT,
    ) -> Job | None:
        """Atomically move the oldest claimable job to RUNNING.

        Claimable means either a PENDING job whose ``run_at`` has come, or a
        RUNNING job whose lock is stale — its worker died between claiming
        and finishing, so the job is handed to a new worker (crash recovery).
        Each claim consumes one attempt and stamps the new lock owner.
        """
        now = now or utcnow()
        stale_before = now - lock_timeout
        runnable_pending = and_(
            Job.status == JobStatus.PENDING,
            or_(Job.run_at.is_(None), Job.run_at <= now),
        )
        orphaned_running = and_(
            Job.status == JobStatus.RUNNING,
            or_(Job.locked_at.is_(None), Job.locked_at <= stale_before),
        )
        stmt = (
            select(Job)
            .where(or_(runnable_pending, orphaned_running))
            .order_by(Job.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = self.session.scalar(stmt)
        if job is None:
            return None
        job.status = JobStatus.RUNNING
        job.attempts += 1
        job.locked_by = worker_id
        job.locked_at = now
        self.session.flush()
        return job

    def mark_succeeded(self, job: Job, *, result: dict[str, Any] | None = None) -> Job:
        job.status = JobStatus.SUCCEEDED
        job.result = result
        job.error = None
        job.locked_by = None
        job.locked_at = None
        self.session.flush()
        return job

    def mark_failed(
        self,
        job: Job,
        *,
        error: str,
        retry: bool = True,
        run_at: datetime | None = None,
    ) -> Job:
        """Record a failure; the job goes back to PENDING while attempts remain.

        ``run_at`` schedules the next attempt (the worker computes the
        exponential backoff); once attempts are exhausted — or ``retry`` is
        False for permanent errors — the job dead-letters as FAILED and is
        never claimed again.
        """
        job.error = error
        job.locked_by = None
        job.locked_at = None
        if retry and job.attempts < job.max_attempts:
            job.status = JobStatus.PENDING
            job.run_at = run_at
        else:
            job.status = JobStatus.FAILED
            job.run_at = None
        self.session.flush()
        return job

    def requeue(self, job: Job) -> Job:
        """Reset a terminal job back to PENDING with a fresh attempt budget.

        Used when a user explicitly asks for the work again (e.g. the document
        retry endpoint) — the idempotency key stays, so there is still exactly
        one job per logical task. Live jobs (PENDING/RUNNING) are refused:
        resetting them would double-execute work a worker may hold right now.
        """
        if job.status not in (JobStatus.SUCCEEDED, JobStatus.FAILED):
            msg = f"only terminal jobs can be requeued (status: {job.status})"
            raise ValueError(msg)
        job.status = JobStatus.PENDING
        job.attempts = 0
        job.run_at = None
        job.error = None
        job.result = None
        job.locked_by = None
        job.locked_at = None
        self.session.flush()
        return job

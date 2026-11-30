"""Worker tests: claim/execute, exponential backoff, dead-letter, crash recovery."""

from collections.abc import Mapping
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from askdocs.db import Database
from askdocs.models import Job, JobStatus, utcnow
from askdocs.repositories.jobs import JobRepository
from askdocs.worker import (
    JobHandler,
    PermanentJobError,
    backoff_delay,
    process_next_job,
    run_worker,
)

BASE = 10.0
CAP = 100.0


def _process(
    session: Session,
    handlers: Mapping[str, JobHandler],
    *,
    worker_id: str = "worker-test",
    now: datetime | None = None,
    lock_timeout: timedelta = timedelta(minutes=5),
) -> Job | None:
    return process_next_job(
        session,
        handlers=handlers,
        worker_id=worker_id,
        now=now,
        lock_timeout=lock_timeout,
        backoff_base_seconds=BASE,
        backoff_max_seconds=CAP,
    )


def test_backoff_delay_grows_exponentially_and_caps() -> None:
    assert backoff_delay(1, base_seconds=BASE, max_seconds=CAP) == timedelta(seconds=10)
    assert backoff_delay(2, base_seconds=BASE, max_seconds=CAP) == timedelta(seconds=20)
    assert backoff_delay(3, base_seconds=BASE, max_seconds=CAP) == timedelta(seconds=40)
    assert backoff_delay(10, base_seconds=BASE, max_seconds=CAP) == timedelta(seconds=100)


def test_process_next_job_returns_none_when_idle(session: Session) -> None:
    assert _process(session, {}) is None


def test_successful_job_records_result_and_releases_lock(session: Session) -> None:
    calls: list = []

    def handler(_session: Session, job: Job) -> dict:
        calls.append(job.id)
        return {"ok": True}

    job = JobRepository(session).enqueue(type="noop", idempotency_key="k1")

    processed = _process(session, {"noop": handler})

    assert processed.id == job.id
    assert processed.status == JobStatus.SUCCEEDED
    assert processed.result == {"ok": True}
    assert processed.error is None
    assert processed.locked_by is None
    assert processed.locked_at is None
    assert calls == [job.id]
    assert _process(session, {"noop": handler}) is None


def test_unknown_job_type_dead_letters_without_retry(session: Session) -> None:
    JobRepository(session).enqueue(type="mystery", idempotency_key="k1", max_attempts=3)
    processed = _process(session, {})

    assert processed is not None
    assert processed.status == JobStatus.FAILED
    assert processed.attempts == 1
    assert "no handler registered" in processed.error
    assert _process(session, {}) is None


def test_transient_failure_retries_with_exponential_backoff(session: Session) -> None:
    def failing(_session: Session, _job: Job) -> None:
        raise RuntimeError("boom")

    handlers = {"flaky": failing}
    t0 = utcnow()
    job = JobRepository(session).enqueue(type="flaky", idempotency_key="k1", max_attempts=5)

    # Attempt 1 fails → back to PENDING, next run after base (10 s).
    processed = _process(session, handlers, now=t0)
    assert processed.id == job.id
    assert processed.status == JobStatus.PENDING
    assert processed.error == "RuntimeError: boom"
    assert processed.run_at == t0 + timedelta(seconds=10)
    assert processed.locked_by is None

    # Not claimable before the backoff elapses.
    assert _process(session, handlers, now=t0 + timedelta(seconds=5)) is None

    # Attempt 2 fails → backoff doubles to 20 s.
    t1 = t0 + timedelta(seconds=10)
    processed = _process(session, handlers, now=t1)
    assert processed.attempts == 2
    assert processed.status == JobStatus.PENDING
    assert processed.run_at == t1 + timedelta(seconds=20)


def test_attempts_exhausted_dead_letters(session: Session) -> None:
    def failing(_session: Session, _job: Job) -> None:
        raise RuntimeError("always")

    handlers = {"flaky": failing}
    JobRepository(session).enqueue(type="flaky", idempotency_key="k1", max_attempts=2)
    t0 = utcnow()

    _process(session, handlers, now=t0)  # attempt 1 → PENDING
    processed = _process(session, handlers, now=t0 + timedelta(seconds=10))  # attempt 2

    assert processed.status == JobStatus.FAILED
    assert processed.attempts == 2
    assert processed.run_at is None
    assert _process(session, handlers, now=t0 + timedelta(hours=1)) is None


def test_permanent_error_skips_remaining_attempts(session: Session) -> None:
    def permanent(_session: Session, _job: Job) -> None:
        raise PermanentJobError("bad payload")

    JobRepository(session).enqueue(type="p", idempotency_key="k1", max_attempts=5)

    processed = _process(session, {"p": permanent})

    assert processed.status == JobStatus.FAILED
    assert processed.attempts == 1
    assert processed.error == "bad payload"


def test_crashed_worker_lock_is_recovered(session: Session) -> None:
    ran_by: list = []

    def handler(_session: Session, job: Job) -> None:
        ran_by.append(job.locked_by)

    handlers = {"slow": handler}
    jobs = JobRepository(session)
    job = jobs.enqueue(type="slow", idempotency_key="k1")
    t0 = utcnow()

    # worker-a claims the job and "crashes": no outcome is ever recorded.
    claimed = jobs.claim_next(worker_id="worker-a", now=t0)
    assert claimed.locked_by == "worker-a"

    # Before the lock timeout the job stays invisible to other workers.
    assert (
        _process(session, handlers, worker_id="worker-b", now=t0 + timedelta(minutes=1))
        is None
    )

    # After the timeout worker-b reclaims the orphaned job and completes it.
    processed = _process(
        session,
        handlers,
        worker_id="worker-b",
        now=t0 + timedelta(minutes=6),
        lock_timeout=timedelta(minutes=5),
    )
    assert processed.id == job.id
    assert processed.status == JobStatus.SUCCEEDED
    assert processed.attempts == 2
    assert ran_by == ["worker-b"]


def test_duplicate_idempotency_key_executes_once(session: Session) -> None:
    calls: list = []

    def handler(_session: Session, job: Job) -> None:
        calls.append(job.id)

    jobs = JobRepository(session)
    first = jobs.enqueue(type="noop", idempotency_key="same-key")
    second = jobs.enqueue(type="noop", idempotency_key="same-key")
    assert first.id == second.id

    _process(session, {"noop": handler})

    assert _process(session, {"noop": handler}) is None
    assert calls == [first.id]
    assert session.scalar(select(func.count()).select_from(Job)) == 1


def test_run_worker_once_drains_queue(db: Database) -> None:
    calls: list = []

    def handler(_session: Session, job: Job) -> None:
        calls.append(job.type)

    with db.session_scope() as session:
        jobs = JobRepository(session)
        jobs.enqueue(type="a", idempotency_key="k1")
        jobs.enqueue(type="a", idempotency_key="k2")

    processed = run_worker(
        db,
        handlers={"a": handler},
        worker_id="worker-test",
        poll_interval_seconds=0.01,
        backoff_base_seconds=BASE,
        backoff_max_seconds=CAP,
        once=True,
    )

    assert processed == 2
    assert calls == ["a", "a"]
    with db.session_scope() as session:
        succeeded = session.scalar(
            select(func.count()).select_from(Job).where(Job.status == JobStatus.SUCCEEDED)
        )
        assert succeeded == 2

"""Repository tests: the database-backed job queue."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from askdocs.models import Job, JobStatus, utcnow
from askdocs.repositories import JobRepository


@pytest.fixture
def jobs(session: Session) -> JobRepository:
    return JobRepository(session)


def test_enqueue_is_idempotent_by_key(session: Session, jobs: JobRepository) -> None:
    first = jobs.enqueue(
        type="ingest_document", idempotency_key="doc:1", payload={"document_id": "1"}
    )
    second = jobs.enqueue(
        type="ingest_document", idempotency_key="doc:1", payload={"document_id": "1"}
    )

    assert first.id == second.id
    assert session.scalar(select(func.count()).select_from(Job)) == 1


def test_duplicate_idempotency_key_rejected_at_database_level(
    session: Session, jobs: JobRepository
) -> None:
    jobs.enqueue(type="a", idempotency_key="k")
    session.add(Job(type="b", idempotency_key="k"))
    with pytest.raises(IntegrityError):
        session.flush()


def test_claim_next_moves_oldest_pending_to_running(jobs: JobRepository) -> None:
    first = jobs.enqueue(type="a", idempotency_key="k1")
    jobs.enqueue(type="b", idempotency_key="k2")

    claimed = jobs.claim_next()

    assert claimed.id == first.id
    assert claimed.status == JobStatus.RUNNING
    assert claimed.attempts == 1


def test_claim_next_skips_future_and_non_pending_jobs(jobs: JobRepository) -> None:
    future = jobs.enqueue(
        type="a", idempotency_key="k1", run_at=utcnow() + timedelta(hours=1)
    )
    done = jobs.enqueue(type="b", idempotency_key="k2")
    jobs.mark_succeeded(done)

    assert jobs.claim_next() is None

    claimed_later = jobs.claim_next(now=utcnow() + timedelta(hours=2))
    assert claimed_later.id == future.id


def test_claim_next_returns_none_when_empty(jobs: JobRepository) -> None:
    assert jobs.claim_next() is None


def test_mark_succeeded_records_result(jobs: JobRepository) -> None:
    job = jobs.enqueue(type="a", idempotency_key="k1")
    claimed = jobs.claim_next()
    jobs.mark_succeeded(claimed, result={"chunks": 12})

    assert job.status == JobStatus.SUCCEEDED
    assert job.result == {"chunks": 12}
    assert job.error is None
    assert jobs.claim_next() is None


def test_failed_job_retries_until_attempts_exhausted(jobs: JobRepository) -> None:
    jobs.enqueue(type="a", idempotency_key="k1", max_attempts=2)

    first_try = jobs.claim_next()
    jobs.mark_failed(first_try, error="transient")
    assert first_try.status == JobStatus.PENDING

    second_try = jobs.claim_next()
    assert second_try.attempts == 2
    jobs.mark_failed(second_try, error="permanent")
    assert second_try.status == JobStatus.FAILED
    assert jobs.claim_next() is None


def test_mark_failed_without_retry_fails_immediately(jobs: JobRepository) -> None:
    jobs.enqueue(type="a", idempotency_key="k1", max_attempts=5)
    claimed = jobs.claim_next()
    jobs.mark_failed(claimed, error="bad input", retry=False)

    assert claimed.status == JobStatus.FAILED
    assert claimed.error == "bad input"


def test_claim_next_records_lock_owner(jobs: JobRepository) -> None:
    jobs.enqueue(type="a", idempotency_key="k1")
    now = utcnow()

    claimed = jobs.claim_next(worker_id="worker-a", now=now)

    assert claimed.locked_by == "worker-a"
    assert claimed.locked_at == now


def test_stale_running_job_is_reclaimed(jobs: JobRepository) -> None:
    job = jobs.enqueue(type="a", idempotency_key="k1")
    t0 = utcnow()
    jobs.claim_next(worker_id="worker-a", now=t0)

    # Within the lock timeout the job stays invisible to other workers.
    assert jobs.claim_next(worker_id="worker-b", now=t0 + timedelta(minutes=1)) is None

    # Past the timeout the orphaned lock is reclaimed by a new worker.
    reclaimed = jobs.claim_next(worker_id="worker-b", now=t0 + timedelta(minutes=6))
    assert reclaimed.id == job.id
    assert reclaimed.locked_by == "worker-b"
    assert reclaimed.attempts == 2


def test_terminal_transitions_release_lock(jobs: JobRepository) -> None:
    jobs.enqueue(type="a", idempotency_key="k1")
    claimed = jobs.claim_next(worker_id="w")
    jobs.mark_succeeded(claimed)
    assert claimed.locked_by is None
    assert claimed.locked_at is None

    jobs.enqueue(type="b", idempotency_key="k2")
    claimed = jobs.claim_next(worker_id="w")
    jobs.mark_failed(claimed, error="boom", retry=False)
    assert claimed.locked_by is None
    assert claimed.locked_at is None


def test_mark_failed_schedules_retry_at_run_at(jobs: JobRepository) -> None:
    jobs.enqueue(type="a", idempotency_key="k1", max_attempts=3)
    t0 = utcnow()
    claimed = jobs.claim_next(now=t0)

    retry_at = t0 + timedelta(seconds=30)
    jobs.mark_failed(claimed, error="transient", run_at=retry_at)

    assert claimed.status == JobStatus.PENDING
    assert claimed.run_at == retry_at
    assert jobs.claim_next(now=t0 + timedelta(seconds=10)) is None
    assert jobs.claim_next(now=retry_at).id == claimed.id


def test_requeue_resets_terminal_job(jobs: JobRepository) -> None:
    job = jobs.enqueue(type="a", idempotency_key="k1", max_attempts=1)
    claimed = jobs.claim_next(worker_id="w")
    jobs.mark_failed(claimed, error="boom")  # attempt budget of 1 → FAILED
    assert job.status == JobStatus.FAILED

    jobs.requeue(job)

    assert job.status == JobStatus.PENDING
    assert job.attempts == 0
    assert job.error is None
    assert job.result is None
    reclaimed = jobs.claim_next(worker_id="w2")
    assert reclaimed.id == job.id


def test_requeue_rejects_live_jobs(jobs: JobRepository) -> None:
    job = jobs.enqueue(type="a", idempotency_key="k1")
    with pytest.raises(ValueError, match="only terminal jobs"):
        jobs.requeue(job)

    jobs.claim_next(worker_id="w")
    with pytest.raises(ValueError, match="only terminal jobs"):
        jobs.requeue(job)

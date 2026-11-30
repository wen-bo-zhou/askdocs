"""Background job model backing the database-backed worker queue.

Jobs are claimed with ``SELECT ... FOR UPDATE SKIP LOCKED`` on PostgreSQL
(SQLite ignores the locking clause, which is safe for the single-process
local worker). ``idempotency_key`` is unique so enqueuing the same logical
job twice — e.g. re-uploading a document — is a no-op instead of duplicate
work.

``locked_by``/``locked_at`` record which worker holds a RUNNING job and
since when: a job whose lock is older than the configured timeout is
assumed orphaned (its worker crashed) and becomes claimable again, which
is what makes the queue survive worker restarts without losing work.
"""

import enum
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Index, Integer, String, Text
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.orm import Mapped, mapped_column

from askdocs.models.base import Base, IdMixin, TimestampMixin


class JobStatus(enum.StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Job(IdMixin, TimestampMixin, Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_run_at", "status", "run_at"),)

    type: Mapped[str] = mapped_column(String(100), index=True)
    status: Mapped[JobStatus] = mapped_column(
        SqlEnum(
            JobStatus, native_enum=False, create_constraint=True, length=32, validate_strings=True
        ),
        default=JobStatus.PENDING,
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True)
    # Earliest time the job may be claimed; NULL means immediately runnable.
    run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Which worker holds this RUNNING job and since when. A RUNNING job whose
    # lock is older than the worker's lock timeout is treated as orphaned and
    # reclaimed, so a crashed worker never strands its in-flight jobs.
    locked_by: Mapped[str | None] = mapped_column(String(100))
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

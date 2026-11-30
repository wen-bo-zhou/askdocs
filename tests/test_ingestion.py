"""Ingestion glue tests: API actions enqueue jobs, the worker ingests documents.

Covers the S05/S06 contract end to end: upload registers exactly one ingest
job per document (dedup-safe), the worker parses and chunks UPLOADED/RETRYING
documents to READY, duplicate delivery causes no repeated side effect, and
the retry endpoint requeues a dead job so a failed document gets a fresh
attempt.
"""

import hashlib
import os
import subprocess
import sys
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from askdocs.db import Database
from askdocs.ingestion import (
    INGEST_JOB_TYPE,
    default_handlers,
    enqueue_ingest_job,
    ingest_idempotency_key,
)
from askdocs.models import Document, DocumentStatus, Job, JobStatus
from askdocs.repositories.identity import UserRepository, WorkspaceRepository
from askdocs.repositories.jobs import JobRepository
from askdocs.repositories.knowledge import DocumentRepository, KnowledgeBaseRepository
from askdocs.storage import LocalFileStorage
from askdocs.worker import process_next_job

MARKDOWN_BYTES = b"# Guide\n\nHello world.\n"


@pytest.fixture
def owner_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("owner@example.com")


@pytest.fixture
def kb_id(client: TestClient, owner_token: str) -> str:
    headers = {"Authorization": f"Bearer {owner_token}"}
    response = client.post(
        "/api/v1/workspaces", json={"name": "Eng", "slug": "eng"}, headers=headers
    )
    assert response.status_code == 201, response.text
    workspace_id = response.json()["id"]
    response = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(client: TestClient, kb_id: str, token: str, content: bytes = MARKDOWN_BYTES):
    return client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("guide.md", content, "text/markdown")},
        headers={"Authorization": f"Bearer {token}"},
    )


def _get_ingest_job(client: TestClient, document_id: str) -> Job | None:
    key = ingest_idempotency_key(uuid.UUID(document_id))
    with client.app.state.db.session_scope() as session:
        return JobRepository(session).get_by_idempotency_key(key)


def _run_worker(client: TestClient, *, now: datetime | None = None) -> Job | None:
    with client.app.state.db.session_scope() as session:
        return process_next_job(
            session,
            handlers=default_handlers(storage=client.app.state.storage),
            worker_id="test-worker",
            now=now,
        )


def _job_count(client: TestClient) -> int:
    with client.app.state.db.session_scope() as session:
        return session.scalar(select(func.count()).select_from(Job))


def test_upload_enqueues_exactly_one_ingest_job(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    response = _upload(client, kb_id, owner_token)
    assert response.status_code == 201, response.text
    document_id = response.json()["id"]

    job = _get_ingest_job(client, document_id)

    assert job is not None
    assert job.type == INGEST_JOB_TYPE
    assert job.status == JobStatus.PENDING
    # S11: the payload also carries the enqueueing request's trace_id so
    # worker logs join the upload request's trace.
    assert job.payload["document_id"] == document_id
    assert isinstance(job.payload["trace_id"], str) and job.payload["trace_id"]
    assert job.idempotency_key == f"{INGEST_JOB_TYPE}:{document_id}"


def test_duplicate_upload_reuses_the_existing_job(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    first = _upload(client, kb_id, owner_token)
    second = _upload(client, kb_id, owner_token)
    assert first.status_code == 201
    assert second.status_code == 200

    assert _job_count(client) == 1
    assert _get_ingest_job(client, first.json()["id"]).id == _get_ingest_job(
        client, second.json()["id"]
    ).id


def test_worker_ingests_uploaded_document_to_ready(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(client, kb_id, owner_token).json()["id"]

    job = _run_worker(client)

    assert job.status == JobStatus.SUCCEEDED
    assert job.result == {"document_id": document_id, "status": "ready", "chunk_count": 1}
    detail = client.get(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{document_id}",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert detail.json()["status"] == DocumentStatus.READY.value


def test_duplicate_delivery_has_no_repeated_side_effect(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(client, kb_id, owner_token).json()["id"]
    first = _run_worker(client)
    assert first.result["status"] == "ready"

    # At-least-once delivery means the same logical task can be enqueued or
    # redelivered; a second run against the already-ingested document must
    # succeed without re-parsing or re-chunking it.
    with client.app.state.db.session_scope() as session:
        JobRepository(session).enqueue(
            type=INGEST_JOB_TYPE,
            idempotency_key=f"{INGEST_JOB_TYPE}:{document_id}:redelivery",
            payload={"document_id": document_id},
        )
    duplicate = _run_worker(client)

    assert duplicate.status == JobStatus.SUCCEEDED
    assert duplicate.result == {"document_id": document_id, "status": "ready", "chunk_count": 1}
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, uuid.UUID(document_id))
        assert document.status == DocumentStatus.READY
        assert len(document.chunks) == 1  # not re-created


def test_missing_document_dead_letters_without_retry(client: TestClient) -> None:
    missing_id = uuid.uuid4()
    with client.app.state.db.session_scope() as session:
        JobRepository(session).enqueue(
            type=INGEST_JOB_TYPE,
            idempotency_key=ingest_idempotency_key(missing_id),
            payload={"document_id": str(missing_id)},
        )

    job = _run_worker(client)

    assert job.status == JobStatus.FAILED
    assert job.attempts == 1
    assert "no longer exists" in job.error
    assert _run_worker(client) is None


def test_invalid_payload_dead_letters_without_retry(client: TestClient) -> None:
    with client.app.state.db.session_scope() as session:
        JobRepository(session).enqueue(
            type=INGEST_JOB_TYPE, idempotency_key="ingest_document:bogus", payload={}
        )

    job = _run_worker(client)

    assert job.status == JobStatus.FAILED
    assert "invalid ingest payload" in job.error


def test_missing_stored_file_dead_letters_without_retry(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(client, kb_id, owner_token).json()["id"]
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, uuid.UUID(document_id))
        client.app.state.storage.delete(document.storage_path)

    job = _run_worker(client)

    assert job.status == JobStatus.FAILED
    assert job.attempts == 1
    assert "missing" in job.error
    assert _run_worker(client) is None


def test_retry_endpoint_requeues_dead_job_for_the_worker(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(client, kb_id, owner_token).json()["id"]

    # Drive the document and its job into the dead-letter state, as a failed
    # ingestion attempt would leave them.
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, uuid.UUID(document_id))
        documents = DocumentRepository(session)
        documents.update_status(document, DocumentStatus.PROCESSING)
        documents.update_status(
            document, DocumentStatus.FAILED, error_message="parse error"
        )
        jobs = JobRepository(session)
        job = jobs.claim_next(worker_id="worker-a")
        jobs.mark_failed(job, error="parse error", retry=False)
    assert _get_ingest_job(client, document_id).status == JobStatus.FAILED

    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{document_id}/retry",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == DocumentStatus.RETRYING.value

    requeued = _get_ingest_job(client, document_id)
    assert requeued.status == JobStatus.PENDING
    assert requeued.attempts == 0
    assert requeued.error is None

    processed = _run_worker(client)
    assert processed.status == JobStatus.SUCCEEDED
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, uuid.UUID(document_id))
        assert document.status == DocumentStatus.READY
        assert len(document.chunks) == 1


def test_worker_cli_once_end_to_end(tmp_path) -> None:
    """``python -m askdocs.worker --once`` against a real file database.

    Regression guard for the ``__main__`` double-import trap: run as a module,
    worker.py must still recognise the ``PermanentJobError`` handlers raise —
    otherwise permanent failures silently retry instead of dead-lettering.
    """
    database_url = f"sqlite:///{tmp_path}/cli.db"
    storage_dir = tmp_path / "storage"
    storage = LocalFileStorage(storage_dir)
    content = MARKDOWN_BYTES
    sha = hashlib.sha256(content).hexdigest()

    database = Database(database_url)
    database.create_all()
    with database.session_scope() as session:
        user = UserRepository(session).create(
            email="cli@example.com", display_name="CLI", password_hash="x"
        )
        workspace = WorkspaceRepository(session).create(
            name="Eng", slug="eng", owner=user
        )
        kb = KnowledgeBaseRepository(session).create(workspace=workspace, name="Handbook")
        storage_path = f"{kb.id}/{sha}.md"
        storage.save(storage_path, content)
        document = DocumentRepository(session).create(
            knowledge_base=kb,
            filename="guide.md",
            content_type="text/markdown",
            size_bytes=len(content),
            sha256=sha,
            storage_path=storage_path,
        )
        jobs = JobRepository(session)
        enqueue_ingest_job(jobs, document)
        enqueue_ingest_job(jobs, document)  # duplicate enqueue stays one job
        missing_id = uuid.uuid4()
        jobs.enqueue(
            type=INGEST_JOB_TYPE,
            idempotency_key=ingest_idempotency_key(missing_id),
            payload={"document_id": str(missing_id)},
        )
        document_id = document.id
    database.dispose()

    result = subprocess.run(
        [sys.executable, "-m", "askdocs.worker", "--once", "--worker-id", "cli-test"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "ASKDOCS_DATABASE_URL": database_url,
            "ASKDOCS_STORAGE_DIR": str(Path(storage_dir)),
        },
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    database = Database(database_url)
    try:
        with database.session_scope() as session:
            jobs = {
                job.idempotency_key: job for job in session.scalars(select(Job))
            }
            assert len(jobs) == 2
            succeeded = jobs[ingest_idempotency_key(document_id)]
            assert succeeded.status == JobStatus.SUCCEEDED
            assert succeeded.attempts == 1
            assert succeeded.result["status"] == "ready"
            dead = jobs[ingest_idempotency_key(missing_id)]
            assert dead.status == JobStatus.FAILED
            assert dead.attempts == 1
            assert "no longer exists" in dead.error
            document = session.get(Document, document_id)
            assert document.status == DocumentStatus.READY
            assert [chunk.text for chunk in document.chunks] == [
                "Hello world."
            ]
            assert document.chunks[0].chunk_metadata["heading"] == "Guide"
    finally:
        database.dispose()

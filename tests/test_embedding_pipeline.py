"""S07 pipeline tests: ingestion embeds chunks; failures fail the document.

Drives the real upload API + worker with the deterministic fake embedding
provider and the SQLite vector index, then checks the two acceptance
properties: a READY document's chunks are vector-searchable, and an
embedding failure lands the document in FAILED with a dead-lettered job.
"""

import uuid
from collections.abc import Callable, Sequence

import pytest
from fastapi.testclient import TestClient

from askdocs.indexing import SQLiteVectorIndex
from askdocs.ingestion import default_handlers, handle_ingest_document
from askdocs.models import Chunk, Document, DocumentStatus, Job, JobStatus
from askdocs.providers import FakeEmbeddingProvider, ProviderError
from askdocs.worker import process_next_job

MARKDOWN = (
    "# Password policy\n\n"
    "Reset your single sign-on password from the identity portal.\n\n"
    "## Expenses\n\n"
    "Meals are reimbursed up to 60 per day while travelling.\n"
)


@pytest.fixture
def owner_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("owner@example.com")


@pytest.fixture
def kb_id(client: TestClient, owner_token: str) -> str:
    headers = {"Authorization": f"Bearer {owner_token}"}
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "Eng", "slug": "eng"}, headers=headers
    ).json()
    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(
    client: TestClient, kb_id: str, token: str, *, filename: str, content: bytes
) -> uuid.UUID:
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": (filename, content, "text/markdown")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    return uuid.UUID(response.json()["id"])


def _run_worker(client: TestClient, **handler_kwargs):
    with client.app.state.db.session_scope() as session:
        job = process_next_job(
            session,
            handlers=default_handlers(**handler_kwargs),
            worker_id="embedding-test",
        )
    assert job is not None
    return job


def test_ready_document_chunks_are_embedded_and_queryable(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(
        client, kb_id, owner_token, filename="policy.md", content=MARKDOWN.encode()
    )
    provider = FakeEmbeddingProvider(dimension=64)
    job = _run_worker(client, storage=client.app.state.storage, embedding_provider=provider)

    assert job.status == JobStatus.SUCCEEDED

    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        assert document.status == DocumentStatus.READY
        chunks = (
            session.query(Chunk)
            .filter_by(document_id=document_id)
            .order_by(Chunk.ordinal)
            .all()
        )
        assert len(chunks) >= 2
        assert all(chunk.embedding is not None for chunk in chunks)
        assert all(chunk.embedding_model == provider.model for chunk in chunks)

        # The acceptance check: after READY, the chunks answer a vector query.
        index = SQLiteVectorIndex(session)
        hits = index.search(
            uuid.UUID(kb_id), provider.embed_query("password reset"), k=5
        )
        assert hits, "ready document's chunks must be searchable"
        assert all(hit.chunk.document_id == document_id for hit in hits)
        password_chunk = next(c for c in chunks if "single sign-on" in c.text)
        assert hits[0].chunk.id == password_chunk.id
        assert hits[0].score > 0.4  # lexical overlap is real in the fake space


def test_duplicate_delivery_keeps_chunks_and_embeddings_unchanged(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(
        client, kb_id, owner_token, filename="policy.md", content=MARKDOWN.encode()
    )
    provider = FakeEmbeddingProvider(dimension=32)
    job = _run_worker(client, storage=client.app.state.storage, embedding_provider=provider)
    assert job.status == JobStatus.SUCCEEDED

    # At-least-once delivery: the same job is handed to the handler again.
    with client.app.state.db.session_scope() as session:
        stored_job = session.query(Job).filter_by(type="ingest_document").one()
        document = session.get(Document, document_id)
        before = [(chunk.ordinal, chunk.embedding) for chunk in document.chunks]
        result = handle_ingest_document(
            session,
            stored_job,
            storage=client.app.state.storage,
            embedding_provider=provider,
        )
    assert result["status"] == "ready"

    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        after = [(chunk.ordinal, chunk.embedding) for chunk in document.chunks]
    assert after == before
    assert len(after) >= 2  # no doubled rows, no re-embedding


class _ExplodingProvider(FakeEmbeddingProvider):
    """Fake that fails like a production provider with a bad API key."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise ProviderError("provider rejected the request: invalid API key")


def test_embedding_failure_marks_document_failed_and_dead_letters(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id = _upload(
        client, kb_id, owner_token, filename="policy.md", content=MARKDOWN.encode()
    )
    job = _run_worker(
        client,
        storage=client.app.state.storage,
        embedding_provider=_ExplodingProvider(),
    )

    assert job.status == JobStatus.FAILED
    assert job.attempts == 1  # permanent: retrying the same provider cannot help
    assert "could not be embedded" in job.error
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        assert document.status == DocumentStatus.FAILED
        assert "embedding failed" in document.error_message
        chunks = session.query(Chunk).filter_by(document_id=document_id).all()
        assert all(chunk.embedding is None for chunk in chunks)


def test_failed_embedding_is_retryable_and_recovers(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    """After the provider is fixed, the retry endpoint re-embeds the document."""
    document_id = _upload(
        client, kb_id, owner_token, filename="policy.md", content=MARKDOWN.encode()
    )
    job = _run_worker(
        client,
        storage=client.app.state.storage,
        embedding_provider=_ExplodingProvider(),
    )
    assert job.status == JobStatus.FAILED

    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{document_id}/retry",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert response.status_code == 200, response.text

    provider = FakeEmbeddingProvider(dimension=32)
    retried = _run_worker(client, storage=client.app.state.storage, embedding_provider=provider)
    assert retried.status == JobStatus.SUCCEEDED
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        assert document.status == DocumentStatus.READY
        assert document.error_message is None
        chunks = session.query(Chunk).filter_by(document_id=document_id).all()
        assert all(chunk.embedding is not None for chunk in chunks)


def test_default_handlers_use_configured_fake_provider(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    """No explicit provider: the handler resolves the fake from settings."""
    document_id = _upload(
        client, kb_id, owner_token, filename="policy.md", content=MARKDOWN.encode()
    )
    job = _run_worker(client, storage=client.app.state.storage)
    assert job.status == JobStatus.SUCCEEDED
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        assert document.status == DocumentStatus.READY
        chunks = session.query(Chunk).filter_by(document_id=document_id).all()
        assert all(chunk.embedding_model == "fake-embedding-v1" for chunk in chunks)

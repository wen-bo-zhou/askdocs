"""End-to-end S06 pipeline tests: upload → worker → parsed, chunked, READY.

Each supported format goes through the real upload API, the real worker, and
the real parsers, and the resulting chunks are checked for text, ordering,
and metadata. Unparseable files must land in FAILED with a user-facing
``error_message`` and a dead-lettered job.
"""

import uuid
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from askdocs.chunking import ChunkingConfig
from askdocs.ingestion import default_handlers
from askdocs.models import Chunk, Document, DocumentStatus, JobStatus
from askdocs.worker import process_next_job
from fixtures_docs import CORRUPT_DOCX_BYTES, docx_bytes, pdf_bytes

LONG_MARKDOWN = (
    "# Handbook\n\n"
    + "\n\n".join(f"Section paragraph number {i}. " + "content " * 30 for i in range(8))
    + "\n"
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


def _upload_and_ingest(
    client: TestClient,
    kb_id: str,
    token: str,
    *,
    filename: str,
    content: bytes,
    content_type: str,
    chunking: ChunkingConfig | None = None,
):
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": (filename, content, content_type)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    document_id = uuid.UUID(response.json()["id"])

    with client.app.state.db.session_scope() as session:
        job = process_next_job(
            session,
            handlers=default_handlers(
                storage=client.app.state.storage, chunking_config=chunking
            ),
            worker_id="pipeline-test",
        )
    assert job is not None
    return document_id, job


def _document_and_chunks(client: TestClient, document_id: uuid.UUID):
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        chunks = (
            session.query(Chunk)
            .filter(Chunk.document_id == document_id)
            .order_by(Chunk.ordinal)
            .all()
        )
        return document, chunks


def test_markdown_document_is_chunked_with_heading_metadata(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="handbook.md",
        content=LONG_MARKDOWN.encode(),
        content_type="text/markdown",
        chunking=ChunkingConfig(chunk_size=400, overlap=80),
    )

    assert job.status == JobStatus.SUCCEEDED
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.READY
    assert document.error_message is None
    assert len(chunks) >= 3  # 8 large paragraphs at 400 chars cannot fit in one
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert len(chunk.text) <= 400
        assert chunk.chunk_metadata["format"] == "markdown"
        assert chunk.chunk_metadata["heading"] == "Handbook"
        assert chunk.token_count >= 1


def test_pdf_document_keeps_page_metadata(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    pdf = pdf_bytes(["Alpha page content here.", "Beta page content here."])
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="report.pdf",
        content=pdf,
        content_type="application/pdf",
    )

    assert job.status == JobStatus.SUCCEEDED
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.READY
    assert len(chunks) == 1  # two short pages fit one chunk
    metadata = chunks[0].chunk_metadata
    assert metadata["format"] == "pdf"
    assert metadata["page_start"] == 1
    assert metadata["page_end"] == 2
    assert "Alpha page content" in chunks[0].text
    assert "Beta page content" in chunks[0].text


def test_docx_document_keeps_heading_hierarchy(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="guide.docx",
        content=docx_bytes(),
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert job.status == JobStatus.SUCCEEDED
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.READY
    per_diem = next(c for c in chunks if "Meals are reimbursed" in c.text)
    assert per_diem.chunk_metadata["heading_path"] == ["Employee Guide", "Expenses", "Per diem"]
    table_chunk = next(c for c in chunks if "Meals | 60" in c.text)
    assert table_chunk.chunk_metadata["format"] == "docx"


def test_corrupt_docx_fails_diagnosably_and_dead_letters(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="broken.docx",
        content=CORRUPT_DOCX_BYTES,
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert job.status == JobStatus.FAILED
    assert job.attempts == 1  # permanent: no retries burned on a corrupt file
    assert "failed to parse" in job.error
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.FAILED
    assert "DOCX" in document.error_message
    assert chunks == []


def test_empty_markdown_fails_diagnosably(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="empty.md",
        content=b"# Only a heading\n",
        content_type="text/markdown",
    )

    assert job.status == JobStatus.FAILED
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.FAILED
    assert "no text content" in document.error_message
    assert chunks == []


def test_failed_parse_is_retryable_after_the_file_is_fixed(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    """The retry endpoint gives a failed document a fresh, successful run."""
    document_id, job = _upload_and_ingest(
        client,
        kb_id,
        owner_token,
        filename="broken.docx",
        content=CORRUPT_DOCX_BYTES,
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert job.status == JobStatus.FAILED

    # Simulate the fix: the stored bytes are replaced by a valid document.
    # save() is content-addressed and no-ops on existing paths, so remove
    # the corrupt file first.
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        client.app.state.storage.delete(document.storage_path)
        client.app.state.storage.save(document.storage_path, docx_bytes())

    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{document_id}/retry",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert response.status_code == 200, response.text

    with client.app.state.db.session_scope() as session:
        retried = process_next_job(
            session,
            handlers=default_handlers(storage=client.app.state.storage),
            worker_id="pipeline-test",
        )
    assert retried.status == JobStatus.SUCCEEDED
    document, chunks = _document_and_chunks(client, document_id)
    assert document.status == DocumentStatus.READY
    assert document.error_message is None
    assert len(chunks) >= 1

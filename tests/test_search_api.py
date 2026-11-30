"""S08 search API tests: permission behaviour, citations, query traces.

Seeds data through the real upload API + worker (default handlers with the
app's own embedder, so query and document vectors share a dimension), then
exercises POST /knowledge-bases/{id}/search. Proves: outsiders get the same
404 as a missing id, candidate citation metadata is complete, repeated
queries return byte-stable orderings, and every search writes a query_traces
row with per-stage diagnostics.
"""

import uuid
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from askdocs.ingestion import default_handlers
from askdocs.models import Chunk, Document, DocumentStatus, JobStatus, QueryTrace
from askdocs.worker import process_next_job

MARKDOWN = (
    "# IT Handbook\n\n"
    "## Password policy\n\n"
    "Reset your single sign-on password from the identity portal.\n\n"
    "## Expenses\n\n"
    "Meals are reimbursed up to 60 per day while travelling.\n"
)

SECRET_MARKDOWN = (
    "# Secret playbook\n\n"
    "## Launch codes\n\n"
    "The password reset launch codes are 8675309.\n"
)


@pytest.fixture
def owner_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("owner@example.com")


@pytest.fixture
def outsider_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("outsider@example.com")


@pytest.fixture
def kb_id(client: TestClient, owner_token: str) -> str:
    return _create_kb(client, owner_token, "eng", "Handbook")


@pytest.fixture
def secret_kb_id(client: TestClient, outsider_token: str) -> str:
    return _create_kb(client, outsider_token, "secret-club", "Playbook")


def _create_kb(client: TestClient, token: str, slug: str, name: str) -> str:
    headers = {"Authorization": f"Bearer {token}"}
    workspace = client.post(
        "/api/v1/workspaces", json={"name": slug, "slug": slug}, headers=headers
    ).json()
    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": name},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _upload(
    client: TestClient, kb: str, token: str, *, filename: str, content: bytes
) -> uuid.UUID:
    response = client.post(
        f"/api/v1/knowledge-bases/{kb}/documents",
        files={"file": (filename, content, "text/markdown")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    return uuid.UUID(response.json()["id"])


def _ingest_all(client: TestClient) -> None:
    """Drain the queue with the app's own providers (matching dimensions)."""
    while True:
        with client.app.state.db.session_scope() as session:
            job = process_next_job(
                session,
                handlers=default_handlers(
                    storage=client.app.state.storage,
                    embedding_provider=client.app.state.embedder,
                ),
                worker_id="search-test",
            )
        if job is None:
            return
        assert job.status == JobStatus.SUCCEEDED, job.result


def _search(client: TestClient, kb: str, token: str, query: str, **extra):
    body = {"query": query, **extra}
    return client.post(
        f"/api/v1/knowledge-bases/{kb}/search",
        json=body,
        headers={"Authorization": f"Bearer {token}"},
    )


def test_search_requires_authentication(client: TestClient, kb_id: str) -> None:
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/search", json={"query": "password"}
    )
    assert response.status_code == 401


def test_search_validates_request_body(client: TestClient, kb_id: str, owner_token: str) -> None:
    assert _search(client, kb_id, owner_token, "").status_code == 422
    assert _search(client, kb_id, owner_token, "x", top_k=0).status_code == 422
    assert _search(client, kb_id, owner_token, "x", top_k=51).status_code == 422


def test_non_member_search_is_404_identical_to_missing(
    client: TestClient, kb_id: str, outsider_token: str
) -> None:
    missing = uuid.uuid4()
    existing = _search(client, kb_id, outsider_token, "password")
    absent = _search(client, str(missing), outsider_token, "password")
    assert existing.status_code == 404
    assert existing.status_code == absent.status_code
    assert existing.content == absent.content


def test_member_search_returns_cited_candidates_and_records_trace(
    client: TestClient, kb_id: str, owner_token: str
) -> None:
    document_id = _upload(
        client, kb_id, owner_token, filename="handbook.md", content=MARKDOWN.encode()
    )
    _ingest_all(client)

    response = _search(client, kb_id, owner_token, "password reset", top_k=3)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["query"] == "password reset"
    assert uuid.UUID(payload["knowledge_base_id"]) == uuid.UUID(kb_id)
    assert len(payload["candidates"]) >= 1
    assert payload["took_ms"] >= 0

    candidate = payload["candidates"][0]
    # Citation metadata completeness: document + chunk + heading + pages.
    assert uuid.UUID(candidate["document_id"]) == document_id
    assert candidate["knowledge_base_id"] == kb_id
    assert candidate["filename"] == "handbook.md"
    assert candidate["heading"] == "Password policy"
    assert candidate["heading_path"] == ["IT Handbook", "Password policy"]
    assert candidate["page_start"] is None  # markdown carries no page numbers
    assert candidate["page_end"] is None
    assert candidate["ordinal"] >= 0
    assert "password" in candidate["text"]
    assert candidate["score"] == candidate["rerank_score"]
    assert candidate["rrf_score"] > 0
    assert candidate["vector_score"] is not None
    assert candidate["fts_score"] is not None

    # The search left a query trace with per-stage retrieval diagnostics.
    with client.app.state.db.session_scope() as session:
        traces = session.query(QueryTrace).all()
    assert len(traces) == 1
    trace = traces[0]
    assert trace.query == "password reset"
    assert trace.latency_ms is not None and trace.latency_ms >= 0
    assert trace.model == client.app.state.reranker.model
    assert {"fts", "vector", "rrf", "rerank"} <= set(trace.retrieval["stages"])
    assert trace.retrieval["knowledge_base_ids"] == [kb_id]


def test_repeated_search_is_order_stable(
    client: TestClient, kb_id: str, owner_token: str
) -> None:
    _upload(client, kb_id, owner_token, filename="handbook.md", content=MARKDOWN.encode())
    _ingest_all(client)

    first = _search(client, kb_id, owner_token, "reimbursed meals").json()
    second = _search(client, kb_id, owner_token, "reimbursed meals").json()
    assert [c["chunk_id"] for c in first["candidates"]] == [
        c["chunk_id"] for c in second["candidates"]
    ]
    assert [c["score"] for c in first["candidates"]] == [
        c["score"] for c in second["candidates"]
    ]


def test_search_never_leaks_other_knowledge_bases(
    client: TestClient,
    kb_id: str,
    secret_kb_id: str,
    owner_token: str,
    outsider_token: str,
) -> None:
    """The secret KB's document matches the query far better, but the owner
    searching their own KB must see only their own KB's chunks."""
    _upload(
        client, secret_kb_id, outsider_token,
        filename="playbook.md", content=SECRET_MARKDOWN.encode(),
    )
    _upload(
        client, kb_id, owner_token, filename="handbook.md", content=MARKDOWN.encode()
    )
    _ingest_all(client)

    response = _search(client, kb_id, owner_token, "password reset launch codes")
    assert response.status_code == 200, response.text
    candidates = response.json()["candidates"]
    assert candidates != []
    assert all(c["knowledge_base_id"] == kb_id for c in candidates)
    assert all("8675309" not in c["text"] for c in candidates)


def test_search_excludes_processing_documents(
    client: TestClient, kb_id: str, owner_token: str
) -> None:
    """A chunk whose document never reached READY stays out of results."""
    document_id = _upload(
        client, kb_id, owner_token, filename="handbook.md", content=MARKDOWN.encode()
    )
    # Simulate a worker stuck mid-ingestion: chunks exist, status PROCESSING.
    # No worker runs — this is exactly the state a retrieval bug would expose.
    with client.app.state.db.session_scope() as session:
        document = session.get(Document, document_id)
        document.status = DocumentStatus.PROCESSING
        session.add(
            Chunk(document_id=document_id, ordinal=0, text="zebra stripes", token_count=2)
        )

    response = _search(client, kb_id, owner_token, "zebra")
    assert response.status_code == 200
    assert response.json()["candidates"] == []

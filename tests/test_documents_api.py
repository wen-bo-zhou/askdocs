"""API tests: document upload, validation, dedup, lifecycle, delete cleanup."""

import hashlib
import uuid
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from askdocs.config import Settings
from askdocs.main import create_app
from askdocs.models import Chunk, DocumentStatus, MembershipRole
from askdocs.repositories.identity import UserRepository, WorkspaceRepository
from askdocs.repositories.knowledge import ChunkRepository, DocumentRepository

TEST_SECRET_KEY = "test-secret-key-for-hmac-signing-32b"

MARKDOWN_BYTES = b"# Guide\n\nHello world.\n"
UPLOAD_URL = "/api/v1/knowledge-bases/{kb_id}/documents"
DOC_URL = "/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}"


@pytest.fixture
def small_limit_client(tmp_path) -> Iterator[TestClient]:
    """A client whose upload ceiling is 64 bytes, to exercise the 413 path."""
    settings = Settings(
        environment="test",
        database_url="sqlite://",
        secret_key=TEST_SECRET_KEY,
        storage_dir=str(tmp_path / "storage"),
        max_upload_bytes=64,
    )
    app = create_app(settings)
    app.state.db.create_all()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def owner_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("owner@example.com")


@pytest.fixture
def workspace_id(client: TestClient, owner_token: str) -> str:
    response = client.post(
        "/api/v1/workspaces",
        json={"name": "Eng", "slug": "eng"},
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def kb_id(client: TestClient, owner_token: str, workspace_id: str) -> str:
    response = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": "Handbook"},
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _upload(
    client: TestClient,
    kb_id: str,
    token: str | None,
    *,
    filename: str = "guide.md",
    content: bytes = MARKDOWN_BYTES,
    content_type: str = "text/markdown",
):
    headers = _auth(token) if token else {}
    return client.post(
        UPLOAD_URL.format(kb_id=kb_id),
        files={"file": (filename, content, content_type)},
        headers=headers,
    )


def _add_member(client: TestClient, workspace_id: str, email: str, role: MembershipRole) -> None:
    with client.app.state.db.session_scope() as session:
        user = UserRepository(session).get_by_email(email)
        assert user is not None
        workspace = WorkspaceRepository(session).get(uuid.UUID(workspace_id))
        assert workspace is not None
        WorkspaceRepository(session).add_member(workspace, user, role=role)


def _set_document_status(
    client: TestClient, kb_id: str, document_id: str, status: DocumentStatus, **kwargs
) -> None:
    with client.app.state.db.session_scope() as session:
        documents = DocumentRepository(session)
        document = documents.get_for_knowledge_base(uuid.UUID(kb_id), uuid.UUID(document_id))
        assert document is not None
        documents.update_status(document, status, **kwargs)


def _storage_path_for(kb_id: str, content: bytes, extension: str) -> str:
    return f"{kb_id}/{hashlib.sha256(content).hexdigest()}{extension}"


# --- upload validation ------------------------------------------------------


def test_upload_document_success(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    response = _upload(client, kb_id, owner_token)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["filename"] == "guide.md"
    assert body["content_type"] == "text/markdown"
    assert body["size_bytes"] == len(MARKDOWN_BYTES)
    assert body["sha256"] == hashlib.sha256(MARKDOWN_BYTES).hexdigest()
    assert body["status"] == "uploaded"
    assert body["knowledge_base_id"] == kb_id
    assert body["error_message"] is None

    # Bytes landed in the storage root at the content-addressed path.
    assert client.app.state.storage.exists(_storage_path_for(kb_id, MARKDOWN_BYTES, ".md"))


@pytest.mark.parametrize("filename", ["evil.exe", "script.sh", "notes.txt", "archive.zip"])
def test_upload_rejects_unsupported_type(
    client: TestClient, owner_token: str, kb_id: str, filename: str
) -> None:
    response = _upload(client, kb_id, owner_token, filename=filename)
    assert response.status_code == 415, response.text
    assert client.app.state.storage.exists(_storage_path_for(kb_id, MARKDOWN_BYTES, ".md")) is False


def test_upload_rejects_empty_file(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    response = _upload(client, kb_id, owner_token, content=b"")
    assert response.status_code == 400, response.text


def test_upload_at_size_limit_accepted(small_limit_client: TestClient) -> None:
    token = _register_and_login(small_limit_client, "tiny@example.com")
    kb = _create_kb(small_limit_client, token)
    response = _upload(small_limit_client, kb, token, content=b"x" * 64)
    assert response.status_code == 201, response.text
    assert response.json()["size_bytes"] == 64


def test_upload_over_size_limit_rejected(small_limit_client: TestClient) -> None:
    token = _register_and_login(small_limit_client, "tiny2@example.com")
    kb = _create_kb(small_limit_client, token)
    response = _upload(small_limit_client, kb, token, content=b"x" * 65)
    assert response.status_code == 413, response.text


def _register_and_login(client: TestClient, email: str) -> str:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "display_name": "T", "password": "correct-horse-battery"},
    )
    assert response.status_code == 201, response.text
    response = client.post(
        "/api/v1/auth/login", json={"email": email, "password": "correct-horse-battery"}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _create_kb(client: TestClient, token: str) -> str:
    response = client.post(
        "/api/v1/workspaces",
        json={"name": "W", "slug": f"w-{uuid.uuid4().hex[:8]}"},
        headers=_auth(token),
    )
    assert response.status_code == 201, response.text
    workspace_id = response.json()["id"]
    response = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": "KB"},
        headers=_auth(token),
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


# --- dedup ------------------------------------------------------------------


def test_duplicate_upload_returns_existing_document(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    first = _upload(client, kb_id, owner_token)
    assert first.status_code == 201, first.text
    second = _upload(client, kb_id, owner_token, filename="renamed-copy.md")
    assert second.status_code == 200, second.text
    assert second.json()["id"] == first.json()["id"]

    listed = client.get(UPLOAD_URL.format(kb_id=kb_id), headers=_auth(owner_token))
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    # Content-addressed storage: still exactly one file on disk.
    assert client.app.state.storage.exists(_storage_path_for(kb_id, MARKDOWN_BYTES, ".md"))


def test_same_content_allowed_in_different_knowledge_bases(
    client: TestClient, owner_token: str, workspace_id: str, kb_id: str
) -> None:
    other = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": "Other"},
        headers=_auth(owner_token),
    )
    assert other.status_code == 201, other.text
    first = _upload(client, kb_id, owner_token)
    second = _upload(client, other.json()["id"], owner_token)
    assert first.status_code == 201 and second.status_code == 201
    assert first.json()["id"] != second.json()["id"]


# --- list / detail ----------------------------------------------------------


def test_list_and_read_documents(client: TestClient, owner_token: str, kb_id: str) -> None:
    one = _upload(client, kb_id, owner_token, filename="one.md", content=b"# one\n")
    two = _upload(client, kb_id, owner_token, filename="two.md", content=b"# two\n")
    assert one.status_code == 201 and two.status_code == 201

    listed = client.get(UPLOAD_URL.format(kb_id=kb_id), headers=_auth(owner_token))
    assert listed.status_code == 200
    assert {d["filename"] for d in listed.json()} == {"one.md", "two.md"}

    doc_id = one.json()["id"]
    detail = client.get(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(owner_token))
    assert detail.status_code == 200
    assert detail.json()["sha256"] == one.json()["sha256"]

    # Status filter narrows the list.
    _set_document_status(client, kb_id, doc_id, DocumentStatus.PROCESSING)
    _set_document_status(client, kb_id, doc_id, DocumentStatus.READY)
    filtered = client.get(
        UPLOAD_URL.format(kb_id=kb_id), params={"status": "ready"}, headers=_auth(owner_token)
    )
    assert filtered.status_code == 200
    assert [d["id"] for d in filtered.json()] == [doc_id]


def test_list_rejects_unknown_status(client: TestClient, owner_token: str, kb_id: str) -> None:
    response = client.get(
        UPLOAD_URL.format(kb_id=kb_id), params={"status": "bogus"}, headers=_auth(owner_token)
    )
    assert response.status_code == 422, response.text


def test_document_from_other_knowledge_base_is_not_found(
    client: TestClient, owner_token: str, workspace_id: str, kb_id: str
) -> None:
    other = client.post(
        f"/api/v1/workspaces/{workspace_id}/knowledge-bases",
        json={"name": "Other"},
        headers=_auth(owner_token),
    )
    assert other.status_code == 201, other.text
    uploaded = _upload(client, kb_id, owner_token)
    doc_id = uploaded.json()["id"]

    leaked = client.get(
        DOC_URL.format(kb_id=other.json()["id"], doc_id=doc_id), headers=_auth(owner_token)
    )
    missing = client.get(
        DOC_URL.format(kb_id=kb_id, doc_id=uuid.uuid4()), headers=_auth(owner_token)
    )
    assert leaked.status_code == 404
    assert leaked.content == missing.content  # no cross-KB existence leak


# --- lifecycle --------------------------------------------------------------


def test_full_lifecycle_uploaded_to_ready(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    doc_id = _upload(client, kb_id, owner_token).json()["id"]
    _set_document_status(client, kb_id, doc_id, DocumentStatus.PROCESSING)
    _set_document_status(client, kb_id, doc_id, DocumentStatus.FAILED, error_message="boom")
    _set_document_status(client, kb_id, doc_id, DocumentStatus.RETRYING)
    _set_document_status(client, kb_id, doc_id, DocumentStatus.PROCESSING)
    _set_document_status(client, kb_id, doc_id, DocumentStatus.READY)

    detail = client.get(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(owner_token))
    assert detail.json()["status"] == "ready"


def test_retry_failed_document(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    doc_id = _upload(client, kb_id, owner_token).json()["id"]
    _set_document_status(client, kb_id, doc_id, DocumentStatus.PROCESSING)
    _set_document_status(client, kb_id, doc_id, DocumentStatus.FAILED, error_message="boom")

    response = client.post(
        DOC_URL.format(kb_id=kb_id, doc_id=doc_id) + "/retry", headers=_auth(owner_token)
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "retrying"

    again = client.post(
        DOC_URL.format(kb_id=kb_id, doc_id=doc_id) + "/retry", headers=_auth(owner_token)
    )
    assert again.status_code == 409, again.text


def test_retry_non_failed_document_rejected(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    doc_id = _upload(client, kb_id, owner_token).json()["id"]
    response = client.post(
        DOC_URL.format(kb_id=kb_id, doc_id=doc_id) + "/retry", headers=_auth(owner_token)
    )
    assert response.status_code == 409, response.text
    detail = client.get(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(owner_token))
    assert detail.json()["status"] == "uploaded"


# --- delete -----------------------------------------------------------------


def test_delete_document_removes_file_and_database_rows(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    uploaded = _upload(client, kb_id, owner_token)
    doc_id = uploaded.json()["id"]
    storage_path = _storage_path_for(kb_id, MARKDOWN_BYTES, ".md")
    assert client.app.state.storage.exists(storage_path)

    # Give the document a chunk so the delete must cascade.
    with client.app.state.db.session_scope() as session:
        document = DocumentRepository(session).get(uuid.UUID(doc_id))
        ChunkRepository(session).add_chunk(document=document, ordinal=0, text="hi", token_count=1)

    response = client.delete(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(owner_token))
    assert response.status_code == 204, response.text

    # File gone, row gone, chunks gone.
    assert client.app.state.storage.exists(storage_path) is False
    with client.app.state.db.session_scope() as session:
        assert DocumentRepository(session).get(uuid.UUID(doc_id)) is None
        assert session.scalar(select(func.count()).select_from(Chunk)) == 0

    detail = client.get(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(owner_token))
    assert detail.status_code == 404


def test_delete_unknown_document_is_404(
    client: TestClient, owner_token: str, kb_id: str
) -> None:
    response = client.delete(
        DOC_URL.format(kb_id=kb_id, doc_id=uuid.uuid4()), headers=_auth(owner_token)
    )
    assert response.status_code == 404


# --- permissions ------------------------------------------------------------


def test_unauthenticated_requests_rejected(
    client: TestClient, kb_id: str
) -> None:
    doc_url = DOC_URL.format(kb_id=kb_id, doc_id=uuid.uuid4())
    assert client.get(UPLOAD_URL.format(kb_id=kb_id)).status_code == 401
    assert _upload(client, kb_id, None).status_code == 401
    assert client.get(doc_url).status_code == 401
    assert client.delete(doc_url).status_code == 401
    assert client.post(doc_url + "/retry").status_code == 401


def test_non_member_gets_404_identical_to_missing(
    client: TestClient,
    owner_token: str,
    kb_id: str,
    register_and_login: Callable[..., str],
) -> None:
    outsider = register_and_login("outsider@example.com")
    uploaded = _upload(client, kb_id, owner_token)
    doc_id = uploaded.json()["id"]
    doc_url = DOC_URL.format(kb_id=kb_id, doc_id=doc_id)
    missing_url = DOC_URL.format(kb_id=kb_id, doc_id=uuid.uuid4())

    assert client.get(UPLOAD_URL.format(kb_id=kb_id), headers=_auth(outsider)).status_code == 404
    assert _upload(client, kb_id, outsider).status_code == 404

    denied_detail = client.get(doc_url, headers=_auth(outsider))
    missing_detail = client.get(missing_url, headers=_auth(outsider))
    assert denied_detail.status_code == 404
    assert denied_detail.content == missing_detail.content

    denied_retry = client.post(doc_url + "/retry", headers=_auth(outsider))
    missing_retry = client.post(missing_url + "/retry", headers=_auth(outsider))
    assert denied_retry.status_code == 404
    assert denied_retry.content == missing_retry.content

    denied_delete = client.delete(doc_url, headers=_auth(outsider))
    missing_delete = client.delete(missing_url, headers=_auth(outsider))
    assert denied_delete.status_code == 404
    assert denied_delete.content == missing_delete.content


def test_member_can_read_but_not_write(
    client: TestClient,
    owner_token: str,
    workspace_id: str,
    kb_id: str,
    register_and_login: Callable[..., str],
) -> None:
    member = register_and_login("member@example.com")
    _add_member(client, workspace_id, "member@example.com", MembershipRole.MEMBER)
    doc_id = _upload(client, kb_id, owner_token).json()["id"]

    listed = client.get(UPLOAD_URL.format(kb_id=kb_id), headers=_auth(member))
    assert listed.status_code == 200
    detail = client.get(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(member))
    assert detail.status_code == 200

    assert _upload(client, kb_id, member).status_code == 403
    assert (
        client.delete(DOC_URL.format(kb_id=kb_id, doc_id=doc_id), headers=_auth(member)).status_code
        == 403
    )
    assert (
        client.post(
            DOC_URL.format(kb_id=kb_id, doc_id=doc_id) + "/retry", headers=_auth(member)
        ).status_code
        == 403
    )

"""Repository tests: knowledge bases, documents, chunks."""

import uuid

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from askdocs.models import (
    Chunk,
    Document,
    DocumentStatus,
    InvalidDocumentTransition,
    KnowledgeBase,
    Workspace,
)
from askdocs.repositories import (
    ChunkInput,
    ChunkRepository,
    DocumentRepository,
    KnowledgeBaseRepository,
    UserRepository,
    WorkspaceRepository,
)


@pytest.fixture
def workspace(session: Session) -> Workspace:
    user = UserRepository(session).create(
        email="u@example.com", display_name="U", password_hash="h"
    )
    return WorkspaceRepository(session).create(name="W", slug="w", owner=user)


@pytest.fixture
def knowledge_base(session: Session, workspace: Workspace):
    return KnowledgeBaseRepository(session).create(workspace=workspace, name="KB")


@pytest.fixture
def documents(session: Session) -> DocumentRepository:
    return DocumentRepository(session)


@pytest.fixture
def chunks(session: Session) -> ChunkRepository:
    return ChunkRepository(session)


def _create_document(documents: DocumentRepository, knowledge_base, sha256: str = "a" * 64):
    return documents.create(
        knowledge_base=knowledge_base,
        filename="guide.md",
        content_type="text/markdown",
        size_bytes=1234,
        sha256=sha256,
        storage_path=f"storage/{sha256}.md",
    )


def test_knowledge_base_crud(session: Session, workspace: Workspace) -> None:
    repo = KnowledgeBaseRepository(session)
    kb = repo.create(workspace=workspace, name="Handbook", description="Company handbook")

    assert repo.get(kb.id).name == "Handbook"
    assert repo.get_by_name(workspace_id=workspace.id, name="Handbook").id == kb.id
    assert [k.id for k in repo.list_for_workspace(workspace.id)] == [kb.id]

    repo.delete(kb)
    assert repo.get(kb.id) is None


def test_knowledge_base_name_unique_per_workspace(
    session: Session, workspace: Workspace, knowledge_base
) -> None:
    with pytest.raises(IntegrityError):
        KnowledgeBaseRepository(session).create(workspace=workspace, name="KB")


def test_same_knowledge_base_name_allowed_in_other_workspace(
    session: Session, knowledge_base
) -> None:
    other = WorkspaceRepository(session).create(name="Other", slug="other")
    kb = KnowledgeBaseRepository(session).create(workspace=other, name="KB")
    assert kb.id is not None


def test_document_crud_and_hash_lookup(
    session: Session, knowledge_base, documents: DocumentRepository
) -> None:
    doc = _create_document(documents, knowledge_base)

    assert doc.status == DocumentStatus.UPLOADED
    assert documents.get_by_hash(knowledge_base_id=knowledge_base.id, sha256="a" * 64).id == doc.id
    assert [d.id for d in documents.list_for_knowledge_base(knowledge_base.id)] == [doc.id]

    documents.update_status(doc, DocumentStatus.PROCESSING)
    documents.update_status(doc, DocumentStatus.FAILED, error_message="parse error")
    assert doc.error_message == "parse error"
    assert documents.list_for_knowledge_base(
        knowledge_base.id, status=DocumentStatus.UPLOADED
    ) == []

    documents.update_status(doc, DocumentStatus.RETRYING)
    assert doc.error_message is None

    documents.delete(doc)
    assert documents.get(doc.id) is None


def test_document_scoped_lookup(
    session: Session, workspace: Workspace, knowledge_base, documents: DocumentRepository
) -> None:
    doc = _create_document(documents, knowledge_base)
    other_kb = KnowledgeBaseRepository(session).create(workspace=workspace, name="Other")

    assert documents.get_for_knowledge_base(knowledge_base.id, doc.id).id == doc.id
    # Same document id under the wrong knowledge base must not resolve.
    assert documents.get_for_knowledge_base(other_kb.id, doc.id) is None
    assert documents.get_for_knowledge_base(knowledge_base.id, uuid.uuid4()) is None


def test_document_status_state_machine(
    session: Session, knowledge_base, documents: DocumentRepository
) -> None:
    # Happy path: uploaded → processing → ready.
    happy = _create_document(documents, knowledge_base)
    documents.update_status(happy, DocumentStatus.PROCESSING)
    documents.update_status(happy, DocumentStatus.READY)
    assert happy.status == DocumentStatus.READY

    # Retry path on a fresh document: failed → retrying → processing → ready.
    retry = _create_document(documents, knowledge_base, sha256="b" * 64)
    documents.update_status(retry, DocumentStatus.PROCESSING)
    documents.update_status(retry, DocumentStatus.FAILED, error_message="boom")
    documents.update_status(retry, DocumentStatus.RETRYING)
    documents.update_status(retry, DocumentStatus.PROCESSING)
    documents.update_status(retry, DocumentStatus.READY)
    assert retry.status == DocumentStatus.READY


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (DocumentStatus.UPLOADED, DocumentStatus.READY),
        (DocumentStatus.UPLOADED, DocumentStatus.FAILED),
        (DocumentStatus.UPLOADED, DocumentStatus.RETRYING),
        (DocumentStatus.PROCESSING, DocumentStatus.UPLOADED),
        (DocumentStatus.PROCESSING, DocumentStatus.RETRYING),
        (DocumentStatus.READY, DocumentStatus.PROCESSING),
        (DocumentStatus.READY, DocumentStatus.FAILED),
        (DocumentStatus.FAILED, DocumentStatus.READY),
        (DocumentStatus.FAILED, DocumentStatus.PROCESSING),
        (DocumentStatus.RETRYING, DocumentStatus.READY),
        (DocumentStatus.RETRYING, DocumentStatus.FAILED),
    ],
)
def test_document_illegal_transitions_rejected(
    session: Session,
    knowledge_base,
    documents: DocumentRepository,
    current: DocumentStatus,
    target: DocumentStatus,
) -> None:
    doc = _create_document(documents, knowledge_base)
    doc.status = current  # direct assignment: this test isolates update_status
    with pytest.raises(InvalidDocumentTransition):
        documents.update_status(doc, target)
    assert doc.status == current  # rejected transitions leave the row untouched


def test_duplicate_content_in_same_knowledge_base_rejected(
    session: Session, knowledge_base, documents: DocumentRepository
) -> None:
    _create_document(documents, knowledge_base)
    with pytest.raises(IntegrityError):
        _create_document(documents, knowledge_base)


def test_same_content_allowed_in_different_knowledge_base(
    session: Session, workspace: Workspace, knowledge_base, documents: DocumentRepository
) -> None:
    other_kb = KnowledgeBaseRepository(session).create(workspace=workspace, name="Other")
    _create_document(documents, knowledge_base)
    doc = _create_document(documents, other_kb)
    assert doc.id is not None


def test_document_requires_existing_knowledge_base(session: Session) -> None:
    session.add(
        Document(
            knowledge_base_id=uuid.uuid4(),
            filename="x.md",
            content_type="text/markdown",
            size_bytes=1,
            sha256="b" * 64,
            storage_path="storage/x.md",
        )
    )
    with pytest.raises(IntegrityError):
        session.flush()


def test_chunk_crud_and_ordering(
    session: Session, knowledge_base, documents: DocumentRepository, chunks: ChunkRepository
) -> None:
    doc = _create_document(documents, knowledge_base)
    chunks.add_chunk(document=doc, ordinal=1, text="second", token_count=2)
    chunks.add_chunk(document=doc, ordinal=0, text="first", token_count=1)

    listed = chunks.list_for_document(doc.id)
    assert [c.text for c in listed] == ["first", "second"]
    assert listed[0].chunk_metadata == {}


def test_duplicate_chunk_ordinal_rejected(
    session: Session, knowledge_base, documents: DocumentRepository, chunks: ChunkRepository
) -> None:
    doc = _create_document(documents, knowledge_base)
    chunks.add_chunk(document=doc, ordinal=0, text="a", token_count=1)
    with pytest.raises(IntegrityError):
        chunks.add_chunk(document=doc, ordinal=0, text="b", token_count=1)


def test_replace_for_document_swaps_chunks(
    session: Session, knowledge_base, documents: DocumentRepository, chunks: ChunkRepository
) -> None:
    doc = _create_document(documents, knowledge_base)
    chunks.add_chunk(document=doc, ordinal=0, text="old", token_count=1)

    replaced = chunks.replace_for_document(
        doc,
        [
            ChunkInput(text="new-1", token_count=2, metadata={"page": 1}),
            ChunkInput(text="new-2", token_count=3),
        ],
    )

    assert [c.ordinal for c in replaced] == [0, 1]
    listed = chunks.list_for_document(doc.id)
    assert [c.text for c in listed] == ["new-1", "new-2"]
    assert listed[0].chunk_metadata == {"page": 1}
    assert session.scalar(select(func.count()).select_from(Chunk)) == 2


def test_delete_document_cascades_chunks(
    session: Session, knowledge_base, documents: DocumentRepository, chunks: ChunkRepository
) -> None:
    doc = _create_document(documents, knowledge_base)
    chunks.add_chunk(document=doc, ordinal=0, text="a", token_count=1)

    documents.delete(doc)

    assert session.scalar(select(func.count()).select_from(Chunk)) == 0


def test_database_level_cascade_knowledge_base_to_chunks(
    session: Session, knowledge_base, documents: DocumentRepository, chunks: ChunkRepository
) -> None:
    """Bulk-deleting a knowledge base must cascade through documents to chunks."""
    doc = _create_document(documents, knowledge_base)
    chunks.add_chunk(document=doc, ordinal=0, text="a", token_count=1)

    session.execute(delete(KnowledgeBase).where(KnowledgeBase.id == knowledge_base.id))
    session.expire_all()

    assert session.scalar(select(func.count()).select_from(Document)) == 0
    assert session.scalar(select(func.count()).select_from(Chunk)) == 0

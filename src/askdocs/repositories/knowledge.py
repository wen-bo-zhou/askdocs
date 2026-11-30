"""Repositories for knowledge bases, documents, and chunks."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, func, select

from askdocs.models import (
    Chunk,
    Document,
    DocumentStatus,
    KnowledgeBase,
    Workspace,
    validate_transition,
)
from askdocs.repositories.base import Repository


class KnowledgeBaseRepository(Repository[KnowledgeBase]):
    model = KnowledgeBase

    def create(
        self, *, workspace: Workspace, name: str, description: str = ""
    ) -> KnowledgeBase:
        return self.add(
            KnowledgeBase(workspace_id=workspace.id, name=name, description=description)
        )

    def get_by_name(self, *, workspace_id: uuid.UUID, name: str) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.workspace_id == workspace_id, KnowledgeBase.name == name
        )
        return self.session.scalar(stmt)

    def list_for_workspace(
        self, workspace_id: uuid.UUID, *, limit: int = 100, offset: int = 0
    ) -> list[KnowledgeBase]:
        stmt = (
            select(KnowledgeBase)
            .where(KnowledgeBase.workspace_id == workspace_id)
            .order_by(KnowledgeBase.created_at)
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))


class DocumentRepository(Repository[Document]):
    model = Document

    def create(
        self,
        *,
        knowledge_base: KnowledgeBase,
        filename: str,
        content_type: str,
        size_bytes: int,
        sha256: str,
        storage_path: str,
    ) -> Document:
        return self.add(
            Document(
                knowledge_base_id=knowledge_base.id,
                filename=filename,
                content_type=content_type,
                size_bytes=size_bytes,
                sha256=sha256,
                storage_path=storage_path,
            )
        )

    def get_by_hash(self, *, knowledge_base_id: uuid.UUID, sha256: str) -> Document | None:
        stmt = select(Document).where(
            Document.knowledge_base_id == knowledge_base_id, Document.sha256 == sha256
        )
        return self.session.scalar(stmt)

    def get_for_knowledge_base(
        self, knowledge_base_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        """Scoped lookup used by nested routes; returns None when the document
        does not exist or belongs to another knowledge base (callers answer
        404 either way, so no cross-KB existence leak)."""
        stmt = select(Document).where(
            Document.knowledge_base_id == knowledge_base_id, Document.id == document_id
        )
        return self.session.scalar(stmt)

    def update_status(
        self, document: Document, status: DocumentStatus, *, error_message: str | None = None
    ) -> Document:
        """Move the document along its lifecycle; illegal transitions raise
        ``InvalidDocumentTransition`` so no code path can skip states."""
        validate_transition(document.status, status)
        document.status = status
        document.error_message = error_message
        self.session.flush()
        return document

    def list_for_knowledge_base(
        self,
        knowledge_base_id: uuid.UUID,
        *,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Document]:
        stmt = select(Document).where(Document.knowledge_base_id == knowledge_base_id)
        if status is not None:
            stmt = stmt.where(Document.status == status)
        stmt = stmt.order_by(Document.created_at).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def count_for_knowledge_base(self, knowledge_base_id: uuid.UUID) -> int:
        """Total documents in the knowledge base, regardless of status — the
        number the per-KB upload quota (S11) is checked against."""
        stmt = (
            select(func.count())
            .select_from(Document)
            .where(Document.knowledge_base_id == knowledge_base_id)
        )
        return int(self.session.scalar(stmt) or 0)


@dataclass(frozen=True)
class ChunkInput:
    """One chunk of a parsed document, in document order."""

    text: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ChunkRepository(Repository[Chunk]):
    model = Chunk

    def add_chunk(
        self,
        *,
        document: Document,
        ordinal: int,
        text: str,
        token_count: int,
        metadata: dict[str, Any] | None = None,
    ) -> Chunk:
        return self.add(
            Chunk(
                document_id=document.id,
                ordinal=ordinal,
                text=text,
                token_count=token_count,
                chunk_metadata=metadata or {},
            )
        )

    def replace_for_document(
        self, document: Document, chunks: Sequence[ChunkInput]
    ) -> list[Chunk]:
        """Swap out a document's chunks atomically — re-ingestion stays idempotent."""
        self.session.execute(delete(Chunk).where(Chunk.document_id == document.id))
        created = [
            Chunk(
                document_id=document.id,
                ordinal=ordinal,
                text=chunk.text,
                token_count=chunk.token_count,
                chunk_metadata=chunk.metadata,
            )
            for ordinal, chunk in enumerate(chunks)
        ]
        self.session.add_all(created)
        self.session.flush()
        return created

    def list_for_document(
        self, document_id: uuid.UUID, *, limit: int = 1000, offset: int = 0
    ) -> list[Chunk]:
        stmt = (
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.ordinal)
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))

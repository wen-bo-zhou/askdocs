"""Knowledge models: knowledge bases, documents, chunks.

``UniqueConstraint(knowledge_base_id, sha256)`` is the database-level half of
content dedup: the same bytes can be uploaded to different knowledge bases,
but never twice into the same one.
"""

import enum
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    BigInteger,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    text,
)
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from askdocs.models.base import Base, IdMixin, TimestampMixin

if TYPE_CHECKING:
    from askdocs.models.identity import Workspace


class DocumentStatus(enum.StrEnum):
    """Lifecycle of one uploaded document.

    ``UPLOADED`` is the state right after a successful upload (S04); the S05
    ingestion worker moves documents through ``PROCESSING`` to ``READY`` or
    ``FAILED``, and a failed document is explicitly put back into ``RETRYING``
    before the worker picks it up again.
    """

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    RETRYING = "retrying"


# The allowed edges of the document lifecycle. Centralised so the repository,
# the API, and the S05 worker all enforce the same machine instead of each
# improvising transitions.
_ALLOWED_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.UPLOADED: frozenset({DocumentStatus.PROCESSING}),
    DocumentStatus.PROCESSING: frozenset(
        {DocumentStatus.READY, DocumentStatus.FAILED}
    ),
    DocumentStatus.FAILED: frozenset({DocumentStatus.RETRYING}),
    DocumentStatus.RETRYING: frozenset({DocumentStatus.PROCESSING}),
    DocumentStatus.READY: frozenset(),
}


class InvalidDocumentTransition(ValueError):
    """Raised when a document status change violates the lifecycle."""

    def __init__(self, current: DocumentStatus, target: DocumentStatus) -> None:
        self.current = current
        self.target = target
        super().__init__(f"cannot transition document from {current} to {target}")


def can_transition(current: DocumentStatus, target: DocumentStatus) -> bool:
    return target in _ALLOWED_TRANSITIONS[current]


def validate_transition(current: DocumentStatus, target: DocumentStatus) -> None:
    if not can_transition(current, target):
        raise InvalidDocumentTransition(current, target)


class KnowledgeBase(IdMixin, TimestampMixin, Base):
    __tablename__ = "knowledge_bases"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")

    workspace: Mapped["Workspace"] = relationship(back_populates="knowledge_bases")
    documents: Mapped[list["Document"]] = relationship(
        back_populates="knowledge_base", cascade="all, delete-orphan"
    )


class Document(IdMixin, TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("knowledge_base_id", "sha256"),
        Index("ix_documents_knowledge_base_id_status", "knowledge_base_id", "status"),
    )

    knowledge_base_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE")
    )
    filename: Mapped[str] = mapped_column(String(500))
    content_type: Mapped[str] = mapped_column(String(200))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    storage_path: Mapped[str] = mapped_column(String(1000))
    status: Mapped[DocumentStatus] = mapped_column(
        SqlEnum(
            DocumentStatus,
            native_enum=False,
            create_constraint=True,
            length=32,
            validate_strings=True,
        ),
        default=DocumentStatus.UPLOADED,
    )
    error_message: Mapped[str | None] = mapped_column(Text)

    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(IdMixin, TimestampMixin, Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "ordinal"),)

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # Dense vector from the S07 embedding provider (JSON array in SQLite;
    # a pgvector/Elasticsearch adapter replaces the storage, not the shape).
    # NULL until the document is embedded; embedding_model records which
    # model produced the vector so a model swap can find stale rows.
    # ``none_as_null=True`` keeps Python None a real SQL NULL — the default
    # would persist the JSON text "null", breaking IS [NOT] NULL filters.
    embedding: Mapped[list[float] | None] = mapped_column(
        JSON(none_as_null=True), nullable=True
    )
    embedding_model: Mapped[str | None] = mapped_column(String(200), nullable=True)

    document: Mapped[Document] = relationship(back_populates="chunks")


# The S08 full-text index. FTS5 virtual tables cannot be expressed as ORM
# models, so the schema lives here as DDL attached to the chunks table: the
# after_create listener fires on ``Base.metadata.create_all`` (tests, scratch
# DBs), while migrations/versions/f6a7b8c9d0e1 issues the same statements for
# long-lived databases. Triggers keep the index in lockstep with the chunks
# table, including ``replace_for_document``'s delete+insert re-ingestion.
#
# The index is a search surface only: it holds chunk ids + text, so deleting
# a chunk (or its document) must always leave the FTS row garbage-collected —
# that is the triggers' job. chunk_id carries no type in FTS5; the trigger
# inserts ``new.id`` in exactly the format ``chunks.id`` stores it, so the
# join ``chunks_fts.chunk_id = chunks.id`` compares like with like.
#
# This DDL is SQLite-only on purpose. Production swaps the local full-text
# search for Elasticsearch/OpenSearch behind the ``FullTextIndex`` interface
# (askdocs.retrieval); the triggers simply never exist there.
_CHUNK_FTS_STATEMENTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
    "USING fts5(chunk_id UNINDEXED, text)",
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts (chunk_id, text) VALUES (new.id, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
        DELETE FROM chunks_fts WHERE chunk_id = old.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE OF text ON chunks BEGIN
        DELETE FROM chunks_fts WHERE chunk_id = old.id;
        INSERT INTO chunks_fts (chunk_id, text) VALUES (new.id, new.text);
    END
    """,
)


def _create_chunk_fts(_table, connection, **_kwargs) -> None:
    if connection.dialect.name != "sqlite":
        return
    for statement in _CHUNK_FTS_STATEMENTS:
        connection.execute(text(statement))


event.listen(Chunk.__table__, "after_create", _create_chunk_fts)

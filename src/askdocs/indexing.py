"""Vector index: where chunk embeddings live and how they are searched.

Local dev stores one embedding per chunk directly on the ``chunks`` row
(SQLite JSON column) and scores with cosine similarity in Python — fine for
the datasets this project verifies against. Production keeps the same
``VectorIndex`` interface but backs it with pgvector (same ``chunks`` table,
a ``vector`` column and an IVFFlat/HNSW index) or an Elasticsearch/OpenSearch
kNN index; both adapters reuse the embedding provider and the write path in
``askdocs.ingestion`` unchanged.

Scope rule that keeps retrieval permission-safe (S08 relies on it): every
search is filtered by ``knowledge_base_id`` at the store, never by post-
filtering results the caller was not allowed to see.
"""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from askdocs.models import Chunk, Document


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between two vectors, in [-1, 1].

    Handles zero vectors (returns 0.0) so a malformed stored embedding can
    never crash a search — it just scores nothing.
    """
    if len(a) != len(b):
        msg = f"vector length mismatch: {len(a)} vs {len(b)}"
        raise ValueError(msg)
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class ScoredChunk:
    """One search hit: the chunk plus its similarity score (higher = closer)."""

    chunk: Chunk
    score: float


class VectorIndex(ABC):
    """Storage-and-search boundary for chunk embeddings.

    Implementations: ``SQLiteVectorIndex`` (local), a pgvector adapter, or an
    Elasticsearch/OpenSearch adapter (production, S12). Callers only ever see
    this interface.
    """

    @abstractmethod
    def upsert_for_document(
        self,
        document: Document,
        vectors: Sequence[Sequence[float]],
        *,
        model: str,
    ) -> None:
        """Store ``vectors`` on the document's chunks, in ``ordinal`` order.

        ``len(vectors)`` must equal the document's chunk count — a partial
        write would silently desync the index from the chunks table.
        """

    @abstractmethod
    def delete_for_document(self, document_id: uuid.UUID) -> None:
        """Remove all embeddings of one document (re-ingestion, document delete)."""

    @abstractmethod
    def search(
        self, knowledge_base_id: uuid.UUID, query_vector: Sequence[float], *, k: int = 10
    ) -> list[ScoredChunk]:
        """The ``k`` chunks of this knowledge base closest to ``query_vector``,
        best first. Chunks without an embedding never appear."""


class SQLiteVectorIndex(VectorIndex):
    """Chunk-embedded-in-SQLite implementation for local dev.

    Scores in Python by scanning the KB's embedded chunks; production swaps
    this for pgvector/Elasticsearch with identical semantics.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_for_document(
        self,
        document: Document,
        vectors: Sequence[Sequence[float]],
        *,
        model: str,
    ) -> None:
        chunks = (
            self.session.execute(
                select(Chunk)
                .where(Chunk.document_id == document.id)
                .order_by(Chunk.ordinal)
            )
            .scalars()
            .all()
        )
        if len(vectors) != len(chunks):
            msg = (
                f"document {document.id} has {len(chunks)} chunks but "
                f"{len(vectors)} vectors were provided"
            )
            raise ValueError(msg)
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = [float(value) for value in vector]
            chunk.embedding_model = model

    def delete_for_document(self, document_id: uuid.UUID) -> None:
        for chunk in self.session.execute(
            select(Chunk).where(Chunk.document_id == document_id)
        ).scalars():
            chunk.embedding = None
            chunk.embedding_model = None

    def search(
        self, knowledge_base_id: uuid.UUID, query_vector: Sequence[float], *, k: int = 10
    ) -> list[ScoredChunk]:
        if k <= 0:
            return []
        rows = self.session.execute(
            select(Chunk, Document.knowledge_base_id)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Document.knowledge_base_id == knowledge_base_id,
                Chunk.embedding.is_not(None),
            )
        ).all()
        scored = [
            ScoredChunk(chunk=chunk, score=cosine_similarity(query_vector, chunk.embedding))
            for chunk, _ in rows
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:k]

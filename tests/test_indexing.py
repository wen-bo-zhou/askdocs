"""Vector index tests: writes land on the chunk rows, search is scoped and ranked.

Local implementation is ``SQLiteVectorIndex`` (cosine over chunk rows in
Python); these tests pin the ``VectorIndex`` contract any production adapter
(pgvector, Elasticsearch) must satisfy.
"""

import uuid

import pytest
from sqlalchemy.orm import Session

from askdocs.indexing import ScoredChunk, SQLiteVectorIndex, VectorIndex, cosine_similarity
from askdocs.models import Chunk, Document, KnowledgeBase, Workspace
from askdocs.providers import FakeEmbeddingProvider


def _seed_document(session: Session, *, kb: KnowledgeBase, name: str) -> Document:
    document = Document(
        knowledge_base_id=kb.id,
        filename=name,
        content_type="text/markdown",
        size_bytes=10,
        sha256=uuid.uuid4().hex,
        storage_path=f"{kb.id}/{uuid.uuid4().hex}.md",
    )
    session.add(document)
    session.flush()
    return document


@pytest.fixture
def kb(session: Session) -> KnowledgeBase:
    workspace = Workspace(name="Eng", slug=f"eng-{uuid.uuid4().hex[:8]}")
    session.add(workspace)
    session.flush()
    kb = KnowledgeBase(workspace_id=workspace.id, name="Handbook")
    session.add(kb)
    session.flush()
    return kb


@pytest.fixture
def other_kb(session: Session) -> KnowledgeBase:
    workspace = Workspace(name="Sales", slug=f"sales-{uuid.uuid4().hex[:8]}")
    session.add(workspace)
    session.flush()
    kb = KnowledgeBase(workspace_id=workspace.id, name="Playbook")
    session.add(kb)
    session.flush()
    return kb


@pytest.fixture
def index(session: Session) -> SQLiteVectorIndex:
    return SQLiteVectorIndex(session)


def _add_chunks(session: Session, document: Document, texts: list[str]) -> list[Chunk]:
    rows = [
        Chunk(
            document_id=document.id,
            ordinal=ordinal,
            text=text,
            token_count=10,
            chunk_metadata={},
        )
        for ordinal, text in enumerate(texts)
    ]
    session.add_all(rows)
    session.flush()
    return rows


def test_upsert_stores_vectors_and_model_on_chunk_rows(
    session: Session, kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    document = _seed_document(session, kb=kb, name="a.md")
    _add_chunks(session, document, ["alpha content", "beta content"])
    provider = FakeEmbeddingProvider(dimension=16)
    vectors = provider.embed(["alpha content", "beta content"])

    index.upsert_for_document(document, vectors, model=provider.model)

    stored = (
        session.query(Chunk).filter_by(document_id=document.id).order_by(Chunk.ordinal).all()
    )
    assert stored[0].embedding == vectors[0]
    assert stored[1].embedding == vectors[1]
    assert all(row.embedding_model == provider.model for row in stored)


def test_upsert_rejects_vector_count_mismatch(
    session: Session, kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    document = _seed_document(session, kb=kb, name="a.md")
    _add_chunks(session, document, ["only one chunk"])
    with pytest.raises(ValueError, match="1 chunks but 2 vectors"):
        index.upsert_for_document(document, [[1.0, 0.0], [0.0, 1.0]], model="test-model")


def test_search_ranks_by_cosine_and_limits_k(
    session: Session, kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    document = _seed_document(session, kb=kb, name="a.md")
    texts = [
        "Kubernetes rollout and deploy process",
        "Meals and travel reimbursement rules",
        "Single sign-on password reset steps",
    ]
    chunks = _add_chunks(session, document, texts)
    provider = FakeEmbeddingProvider(dimension=64)
    index.upsert_for_document(document, provider.embed(texts), model=provider.model)

    query = provider.embed_query("how do I reset my password")
    hits = index.search(kb.id, query, k=2)

    assert len(hits) == 2
    assert all(isinstance(hit, ScoredChunk) for hit in hits)
    # Best first, scores descending, and the top hit is the password chunk.
    assert hits[0].chunk.id == chunks[2].id
    assert hits[0].score > hits[1].score
    assert hits[0].score == pytest.approx(cosine_similarity(query, chunks[2].embedding))


def test_search_is_scoped_to_the_knowledge_base(
    session: Session, kb: KnowledgeBase, other_kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    ours = _seed_document(session, kb=kb, name="ours.md")
    theirs = _seed_document(session, kb=other_kb, name="theirs.md")
    _add_chunks(session, ours, ["shared topic in the engineering handbook"])
    _add_chunks(session, theirs, ["shared topic in the sales playbook"])
    provider = FakeEmbeddingProvider(dimension=32)
    index.upsert_for_document(ours, provider.embed(["shared topic in the engineering handbook"]),
                              model=provider.model)
    index.upsert_for_document(
        theirs, provider.embed(["shared topic in the sales playbook"]), model=provider.model
    )

    hits = index.search(kb.id, provider.embed_query("shared topic"), k=10)

    assert len(hits) == 1
    assert hits[0].chunk.document_id == ours.id


def test_search_skips_chunks_without_embedding(
    session: Session, kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    document = _seed_document(session, kb=kb, name="a.md")
    chunks = _add_chunks(session, document, ["embedded text", "not embedded yet"])
    provider = FakeEmbeddingProvider(dimension=16)
    index.upsert_for_document(
        document, provider.embed(["embedded text", "not embedded yet"]), model=provider.model
    )
    # Simulate a chunk written before embedding existed (NULL column).
    chunks[1].embedding = None
    chunks[1].embedding_model = None
    session.flush()

    hits = index.search(kb.id, provider.embed_query("embedded text"), k=10)

    assert [hit.chunk.text for hit in hits] == ["embedded text"]


def test_delete_for_document_clears_embeddings(
    session: Session, kb: KnowledgeBase, index: SQLiteVectorIndex
) -> None:
    document = _seed_document(session, kb=kb, name="a.md")
    _add_chunks(session, document, ["alpha", "beta"])
    provider = FakeEmbeddingProvider(dimension=16)
    index.upsert_for_document(document, provider.embed(["alpha", "beta"]), model=provider.model)

    index.delete_for_document(document.id)

    rows = session.query(Chunk).filter_by(document_id=document.id).all()
    assert all(row.embedding is None and row.embedding_model is None for row in rows)
    assert index.search(kb.id, provider.embed_query("alpha"), k=10) == []


def test_cosine_similarity_handles_zero_and_mismatched_vectors() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="length mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])


def test_vector_index_interface_is_abstract() -> None:
    with pytest.raises(TypeError):
        VectorIndex()  # type: ignore[abstract]

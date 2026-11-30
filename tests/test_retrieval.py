"""S08 retrieval tests: FTS5/BM25, RRF fusion, hybrid search, permission safety.

Acceptance properties under test:

* a knowledge base outside the accessible id set never contributes a
  candidate (the store filters by knowledge base, nothing is post-filtered);
* fused hybrid ordering is deterministic for identical inputs;
* every candidate carries complete citation metadata (document, chunk,
  heading, pages);
* the FTS index stays in sync with chunk writes (replace/delete) via triggers.
"""

import uuid
from collections.abc import Sequence

import pytest
from sqlalchemy.orm import Session

from askdocs.indexing import SQLiteVectorIndex
from askdocs.models import Chunk, Document, DocumentStatus, KnowledgeBase, Workspace
from askdocs.providers import (
    EmbeddingProvider,
    FakeEmbeddingProvider,
    RerankerProvider,
)
from askdocs.repositories.knowledge import ChunkInput, ChunkRepository
from askdocs.retrieval import (
    CitationCandidate,
    FullTextIndex,
    SQLiteFTSIndex,
    hybrid_search,
    rrf_fuse,
    sanitize_fts_query,
)

METADATA = {
    "format": "markdown",
    "heading_path": ["Guide", "Password policy"],
    "heading": "Password policy",
    "page_start": 3,
    "page_end": 4,
    "char_count": 60,
}


@pytest.fixture
def kb_a(session: Session) -> KnowledgeBase:
    return _make_kb(session, "alpha")


@pytest.fixture
def kb_b(session: Session) -> KnowledgeBase:
    return _make_kb(session, "bravo")


def _make_kb(session: Session, slug: str) -> KnowledgeBase:
    workspace = Workspace(name=f"WS {slug}", slug=f"ws-{slug}")
    session.add(workspace)
    session.flush()
    kb = KnowledgeBase(workspace_id=workspace.id, name=f"KB {slug}")
    session.add(kb)
    session.flush()
    return kb


def _add_document(
    session: Session,
    kb: KnowledgeBase,
    chunks: Sequence[str],
    *,
    filename: str = "doc.md",
    status: DocumentStatus = DocumentStatus.READY,
    metadata: dict | None = None,
) -> Document:
    document = Document(
        knowledge_base_id=kb.id,
        filename=filename,
        content_type="text/markdown",
        size_bytes=sum(len(text) for text in chunks),
        sha256=uuid.uuid4().hex,
        storage_path="memory",
        status=status,
    )
    session.add(document)
    session.flush()
    for ordinal, text in enumerate(chunks):
        session.add(
            Chunk(
                document_id=document.id,
                ordinal=ordinal,
                text=text,
                token_count=10,
                chunk_metadata=metadata or METADATA,
            )
        )
    session.flush()
    return document


def _embed(
    session: Session, document: Document, provider: EmbeddingProvider
) -> None:
    chunks = (
        session.query(Chunk)
        .filter_by(document_id=document.id)
        .order_by(Chunk.ordinal)
        .all()
    )
    SQLiteVectorIndex(session).upsert_for_document(
        document, provider.embed([chunk.text for chunk in chunks]), model=provider.model
    )
    session.flush()


# --------------------------------------------------------------------------
# sanitize_fts_query
# --------------------------------------------------------------------------


def test_sanitize_fts_query_joins_tokens_with_or() -> None:
    assert sanitize_fts_query("Reset, your password!") == "reset OR your OR password"


def test_sanitize_fts_query_handles_cjk_and_punctuation() -> None:
    assert sanitize_fts_query("密码 重置") == "密 OR 码 OR 重 OR 置"
    assert sanitize_fts_query("!!!") == ""


# --------------------------------------------------------------------------
# SQLiteFTSIndex (BM25)
# --------------------------------------------------------------------------


def test_fts_ranks_chunks_by_term_overlap(session: Session, kb_a: KnowledgeBase) -> None:
    document = _add_document(
        session,
        kb_a,
        [
            "the quick brown fox jumps over the lazy dog",
            "quick quick quick quick brown",
        ],
    )
    hits = SQLiteFTSIndex(session).search([kb_a.id], "quick brown", k=5)
    assert [hit.chunk.ordinal for hit in hits] == [1, 0]
    # Scores are negated bm25: higher = better, consistent with the vector side.
    assert hits[0].score > hits[1].score
    assert {hit.chunk.document_id for hit in hits} == {document.id}


def test_fts_is_scoped_to_the_accessible_knowledge_bases(
    session: Session, kb_a: KnowledgeBase, kb_b: KnowledgeBase
) -> None:
    _add_document(session, kb_a, ["zebra stripes"], filename="a.md")
    _add_document(session, kb_b, ["zebra crossing"], filename="b.md")

    hits = SQLiteFTSIndex(session).search([kb_a.id], "zebra", k=5)
    assert len(hits) == 1
    assert hits[0].chunk.document.filename == "a.md"

    hits = SQLiteFTSIndex(session).search([kb_a.id, kb_b.id], "zebra", k=5)
    assert {hit.chunk.document.filename for hit in hits} == {"a.md", "b.md"}


def test_fts_returns_nothing_for_empty_accessible_set(
    session: Session, kb_a: KnowledgeBase
) -> None:
    _add_document(session, kb_a, ["zebra stripes"])
    assert SQLiteFTSIndex(session).search([], "zebra", k=5) == []


def test_fts_only_searches_ready_documents(session: Session, kb_a: KnowledgeBase) -> None:
    _add_document(session, kb_a, ["zebra ready"], filename="ready.md")
    _add_document(
        session, kb_a, ["zebra processing"], filename="busy.md",
        status=DocumentStatus.PROCESSING,
    )
    hits = SQLiteFTSIndex(session).search([kb_a.id], "zebra", k=5)
    assert [hit.chunk.document.filename for hit in hits] == ["ready.md"]


def test_fts_sanitized_query_never_raises(session: Session, kb_a: KnowledgeBase) -> None:
    _add_document(session, kb_a, ["zebra crossing signs"])
    hits = SQLiteFTSIndex(session).search([kb_a.id], "(zebra) OR \"signs:*\"", k=5)
    assert len(hits) == 1
    assert SQLiteFTSIndex(session).search([kb_a.id], "???", k=5) == []


def test_fts_follows_chunk_replace_and_document_delete(
    session: Session, kb_a: KnowledgeBase
) -> None:
    document = _add_document(session, kb_a, ["oldword alpha"])
    assert len(SQLiteFTSIndex(session).search([kb_a.id], "oldword", k=5)) == 1

    ChunkRepository(session).replace_for_document(
        document, [ChunkInput(text="newword alpha", token_count=2)]
    )
    session.flush()
    assert SQLiteFTSIndex(session).search([kb_a.id], "oldword", k=5) == []
    assert len(SQLiteFTSIndex(session).search([kb_a.id], "newword", k=5)) == 1

    session.delete(document)
    session.flush()
    assert SQLiteFTSIndex(session).search([kb_a.id], "newword", k=5) == []
    assert SQLiteFTSIndex(session).search([kb_a.id], "alpha", k=5) == []


def test_full_text_index_is_an_interface(session: Session) -> None:
    with pytest.raises(TypeError):
        FullTextIndex()  # type: ignore[abstract]


# --------------------------------------------------------------------------
# RRF fusion
# --------------------------------------------------------------------------


def test_rrf_fuse_combines_rankings() -> None:
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    fused = rrf_fuse([[a, b], [b, c]], k=60)
    assert fused[b] == pytest.approx(1 / 60 + 1 / 61)
    assert fused[a] == pytest.approx(1 / 60)
    assert fused[c] == pytest.approx(1 / 61)
    assert fused[b] > fused[a] > fused[c]


def test_rrf_fuse_empty_rankings() -> None:
    assert rrf_fuse([]) == {}
    assert rrf_fuse([[], []]) == {}


def test_rrf_fuse_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="RRF k"):
        rrf_fuse([[uuid.uuid4()]], k=0)


# --------------------------------------------------------------------------
# hybrid_search
# --------------------------------------------------------------------------


def _hybrid(
    session: Session, kb_ids, query: str, provider: EmbeddingProvider, **kwargs
) -> list[CitationCandidate]:
    outcome = hybrid_search(
        session,
        query=query,
        knowledge_base_ids=kb_ids,
        embedder=provider,
        vector_index=SQLiteVectorIndex(session),
        **kwargs,
    )
    return outcome.candidates


def test_unauthorized_kb_content_never_enters_candidates(
    session: Session, kb_a: KnowledgeBase, kb_b: KnowledgeBase
) -> None:
    """The acceptance test: kb_b holds the single most on-point chunk for the
    query, but the caller can only see kb_a — no kb_b chunk may appear."""
    provider = FakeEmbeddingProvider(dimension=64)
    doc_a = _add_document(session, kb_a, ["giraffes have long necks"], filename="a.md")
    _embed(session, doc_a, provider)
    doc_b = _add_document(
        session, kb_b, ["zebra zebra zebra stripes"], filename="secret.md"
    )
    _embed(session, doc_b, provider)

    candidates = _hybrid(session, [kb_a.id], "zebra stripes", provider)
    assert candidates != []
    assert all(c.knowledge_base_id == kb_a.id for c in candidates)
    assert all(c.document_id != doc_b.id for c in candidates)


def test_empty_accessible_set_short_circuits(
    session: Session, kb_a: KnowledgeBase
) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(session, kb_a, ["zebra stripes"])
    _embed(session, document, provider)

    outcome = hybrid_search(
        session,
        query="zebra",
        knowledge_base_ids=[],
        embedder=provider,
        vector_index=SQLiteVectorIndex(session),
    )
    assert outcome.candidates == []
    assert outcome.diagnostics["stages"]["access"] == {"accessible_knowledge_bases": 0}


def test_chunk_in_both_rankings_outranks_fts_only_chunk(
    session: Session, kb_a: KnowledgeBase
) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    embedded = _add_document(session, kb_a, ["zebra stripes"], filename="embedded.md")
    _embed(session, embedded, provider)
    # Not embedded yet (e.g. ingestion still running): FTS can see it, the
    # vector index cannot.
    _add_document(session, kb_a, ["zebra crossing"], filename="pending.md")

    candidates = _hybrid(
        session, [kb_a.id], "zebra stripes", provider, reranker=None
    )
    assert [c.filename for c in candidates] == ["embedded.md", "pending.md"]
    assert candidates[0].fts_score is not None
    assert candidates[0].vector_score is not None
    assert candidates[1].vector_score is None
    # RRF: two-retriever agreement beats a single-retriever hit.
    assert candidates[0].rrf_score > candidates[1].rrf_score


def test_reranker_reorders_fused_candidates(
    session: Session, kb_a: KnowledgeBase
) -> None:
    """A scripted reranker must be able to override the fused order, and its
    scores must land on the candidates."""

    class ScriptedReranker(RerankerProvider):
        model = "scripted"

        def rerank(self, query, documents):
            # Ascending along the fused pool: the best fused candidate must
            # end up last, whatever RRF decided.
            return [float(index) for index in range(len(documents))]

    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(
        session,
        kb_a,
        ["zebra stripes crossing", "zebra stripes", "zebra crossing signs"],
    )
    _embed(session, document, provider)

    baseline = _hybrid(session, [kb_a.id], "zebra stripes", provider)
    reranked = _hybrid(
        session, [kb_a.id], "zebra stripes", provider, reranker=ScriptedReranker()
    )
    assert [c.chunk_id for c in reranked] == [c.chunk_id for c in reversed(baseline)]
    assert all(c.rerank_score is not None for c in reranked)
    assert reranked[0].rerank_score == float(len(baseline) - 1)


def test_reranker_score_count_mismatch_raises(
    session: Session, kb_a: KnowledgeBase
) -> None:
    class BrokenReranker(RerankerProvider):
        model = "broken"

        def rerank(self, query, documents):
            # Always one score too many, whatever the pool size.
            return [1.0] * (len(documents) + 1)

    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(session, kb_a, ["zebra stripes"])
    _embed(session, document, provider)

    with pytest.raises(ValueError, match="reranker returned"):
        _hybrid(session, [kb_a.id], "zebra", provider, reranker=BrokenReranker())


def test_hybrid_ordering_is_deterministic(
    session: Session, kb_a: KnowledgeBase
) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(
        session,
        kb_a,
        [
            "zebra stripes crossing guard",
            "zebra stripes",
            "crossing guard zebra",
            "unrelated giraffe",
        ],
    )
    _embed(session, document, provider)

    first = _hybrid(session, [kb_a.id], "zebra crossing", provider)
    second = _hybrid(session, [kb_a.id], "zebra crossing", provider)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.final_score for c in first] == [c.final_score for c in second]


def test_candidates_carry_complete_citation_metadata(
    session: Session, kb_a: KnowledgeBase
) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(session, kb_a, ["zebra stripes"], filename="safari.md")
    _embed(session, document, provider)

    candidates = _hybrid(session, [kb_a.id], "zebra stripes", provider)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.chunk_id is not None
    assert candidate.document_id == document.id
    assert candidate.knowledge_base_id == kb_a.id
    assert candidate.filename == "safari.md"
    assert candidate.ordinal == 0
    assert "zebra" in candidate.text
    assert candidate.heading == "Password policy"
    assert candidate.heading_path == ("Guide", "Password policy")
    assert candidate.page_start == 3
    assert candidate.page_end == 4
    assert candidate.score == candidate.final_score


def test_top_k_limits_candidates(session: Session, kb_a: KnowledgeBase) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    texts = [f"zebra stripes paragraph {index}" for index in range(8)]
    document = _add_document(session, kb_a, texts)
    _embed(session, document, provider)

    candidates = _hybrid(session, [kb_a.id], "zebra stripes", provider, top_k=3)
    assert len(candidates) == 3


def test_hybrid_diagnostics_record_every_stage(
    session: Session, kb_a: KnowledgeBase
) -> None:
    provider = FakeEmbeddingProvider(dimension=64)
    document = _add_document(session, kb_a, ["zebra stripes"])
    _embed(session, document, provider)

    outcome = hybrid_search(
        session,
        query="zebra",
        knowledge_base_ids=[kb_a.id],
        embedder=provider,
        vector_index=SQLiteVectorIndex(session),
        reranker=None,
    )
    stages = outcome.diagnostics["stages"]
    assert {"fts", "vector", "rrf", "rerank"} <= stages.keys()
    assert stages["fts"]["candidates"] >= 1
    assert stages["vector"]["candidates"] >= 1
    assert stages["rerank"]["applied"] is False
    assert outcome.diagnostics["embedding_model"] == provider.model
    assert outcome.diagnostics["took_ms"] >= 0

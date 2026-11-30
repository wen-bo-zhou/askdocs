"""Permission-safe hybrid retrieval: FTS5/BM25 + vector cosine, RRF fusion.

One query is answered by two independent retrievers over *only* the knowledge
bases the caller may access:

* ``SQLiteFTSIndex`` — SQLite FTS5 with BM25 ranking over chunk text (the
  ``chunks_fts`` virtual table, kept in sync by triggers on ``chunks``).
  Lexical: exact words win, semantics are absent.
* ``VectorIndex`` (S07) — cosine similarity over the chunk embeddings.
  Semantic-ish: paraphrases rank, rare words can miss.

Rankings from the two are merged with Reciprocal Rank Fusion (RRF), which has
no calibration requirements between the score scales, then an optional
``RerankerProvider`` re-scores the fused pool and produces the final order.

Permission safety is structural, not a filter bolted on afterwards: every
stage receives the caller-accessible knowledge-base id set at the store
boundary. The FTS query carries ``knowledge_base_id IN (...)`` into SQL; the
vector index searches one knowledge base at a time. An empty accessible set
returns nothing without ever touching the index. Document-level hygiene on
top: only ``READY`` documents are searchable, so a mid-reingestion chunk can
never leak into results.

Production keeps this module's interfaces (``FullTextIndex``, ``hybrid_search``)
and swaps storage: Elasticsearch/OpenSearch for FTS, pgvector for vectors.
"""

import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, select, text
from sqlalchemy.orm import Session

from askdocs.indexing import ScoredChunk, VectorIndex
from askdocs.models import Chunk, Document, DocumentStatus
from askdocs.providers import EmbeddingProvider, RerankerProvider

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# RRF constant: rank weight 1/(rrf_k + rank). 60 is the canonical value from
# the RRF paper; it heavily favours chunks both retrievers agree on while
# still letting a single-retriever hit surface.
DEFAULT_RRF_K = 60


def sanitize_fts_query(query: str) -> str:
    """Reduce free text to an FTS5-safe ``term OR term …`` expression.

    FTS5 MATCH is a query language: raw user input (quotes, colons, unbalanced
    operators) raises syntax errors. Tokenising to lowercase word/CJK tokens
    and OR-ing them makes any input safe and the semantics predictable.
    Returns "" when nothing searchable remains.
    """
    lowered = query.lower()
    tokens = _TOKEN_RE.findall(lowered)
    tokens.extend(char for char in lowered if "一" <= char <= "鿿")
    return " OR ".join(tokens)


class FullTextIndex(ABC):
    """Lexical search boundary. Implementations: SQLite FTS5 (local),
    Elasticsearch/OpenSearch (production) — same contract."""

    @abstractmethod
    def search(
        self, knowledge_base_ids: Sequence[uuid.UUID], query: str, *, k: int = 25
    ) -> list[ScoredChunk]:
        """The ``k`` chunks best matching ``query`` across the given knowledge
        bases, best first, higher score = better match. An empty id set yields
        no results — the caller's permission boundary, enforced at the store."""


class SQLiteFTSIndex(FullTextIndex):
    """BM25 over the ``chunks_fts`` FTS5 table (see askdocs.models.knowledge).

    The filter ``d.knowledge_base_id IN (:kb_ids)`` is part of the query, not
    a post-filter, so chunks outside the accessible set never enter the
    candidate list at all.
    """

    _SEARCH_SQL = text(
        "SELECT chunk.id AS chunk_id, bm25(chunks_fts) AS bm25_score"
        " FROM chunks_fts"
        " JOIN chunks AS chunk ON chunk.id = chunks_fts.chunk_id"
        " JOIN documents AS d ON d.id = chunk.document_id"
        " WHERE chunks_fts MATCH :match"
        " AND d.knowledge_base_id IN :kb_ids"
        " AND d.status = :ready_status"
        " ORDER BY bm25(chunks_fts) ASC"
        " LIMIT :k"
    ).bindparams(bindparam("kb_ids", expanding=True))

    def __init__(self, session: Session) -> None:
        self.session = session

    def search(
        self, knowledge_base_ids: Sequence[uuid.UUID], query: str, *, k: int = 25
    ) -> list[ScoredChunk]:
        if k <= 0 or not knowledge_base_ids:
            return []
        match = sanitize_fts_query(query)
        if not match:
            return []
        # chunks.id is stored as 32-char hex (SQLAlchemy Uuid on SQLite);
        # bind ids in exactly that shape.
        kb_hex = [str(kb_id).replace("-", "") for kb_id in knowledge_base_ids]
        rows = self.session.execute(
            self._SEARCH_SQL,
            {
                "match": match,
                "kb_ids": kb_hex,
                "ready_status": DocumentStatus.READY.name,
                "k": k,
            },
        ).all()
        ranked_ids = [uuid.UUID(hex=row.chunk_id) for row in rows]
        chunks = {
            chunk.id: chunk
            for chunk in self.session.scalars(
                select(Chunk).where(Chunk.id.in_(ranked_ids))
            )
        }
        hits: list[ScoredChunk] = []
        for chunk_id, row in zip(ranked_ids, rows, strict=True):
            # bm25 returns negative values where *more* negative is a better
            # match; negate so the whole module shares "higher = better".
            hits.append(ScoredChunk(chunk=chunks[chunk_id], score=-float(row.bm25_score)))
        return hits


def rrf_fuse(
    rankings: Sequence[Sequence[uuid.UUID]], *, k: int = DEFAULT_RRF_K
) -> dict[uuid.UUID, float]:
    """Reciprocal Rank Fusion over per-retriever rankings (best first).

    score(chunk) = Σ_retrievers 1 / (k + rank). Chunks absent from a ranking
    simply contribute nothing. Deterministic: dict insertion follows ranking
    order, so callers sorting by (-score, stable tiebreak) get stable output.
    """
    if k <= 0:
        msg = f"RRF k must be positive, got {k}"
        raise ValueError(msg)
    fused: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


@dataclass(frozen=True)
class CitationCandidate:
    """One retrieved chunk, carrying everything a citation (S09) needs to
    point at its source: document, chunk ordinal, section heading, pages."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    knowledge_base_id: uuid.UUID
    filename: str
    ordinal: int
    text: str
    heading: str | None
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    fts_score: float | None
    vector_score: float | None
    rrf_score: float
    rerank_score: float | None

    @property
    def final_score(self) -> float:
        """The score that produced the returned order: reranker when one ran,
        fused RRF otherwise."""
        if self.rerank_score is not None:
            return self.rerank_score
        return self.rrf_score

    @property
    def score(self) -> float:
        """Alias for ``final_score`` — the candidate's ordering score."""
        return self.final_score


@dataclass(frozen=True)
class RetrievalOutcome:
    candidates: list[CitationCandidate]
    diagnostics: dict[str, Any]


def citation_candidate(
    chunk: Chunk, document: Document, *, fts_score: float | None,
    vector_score: float | None, rrf_score: float, rerank_score: float | None,
) -> CitationCandidate:
    """Build a candidate from a chunk row and its document.

    Public so alternative retrievers (the evaluation harness's pure-vector
    configuration) assemble candidates with the same metadata contract.
    """
    metadata = chunk.chunk_metadata or {}
    heading_path = tuple(str(item) for item in metadata.get("heading_path") or ())
    return CitationCandidate(
        chunk_id=chunk.id,
        document_id=document.id,
        knowledge_base_id=document.knowledge_base_id,
        filename=document.filename,
        ordinal=chunk.ordinal,
        text=chunk.text,
        heading=metadata.get("heading"),
        heading_path=heading_path,
        page_start=metadata.get("page_start"),
        page_end=metadata.get("page_end"),
        fts_score=fts_score,
        vector_score=vector_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def hybrid_search(
    session: Session,
    *,
    query: str,
    knowledge_base_ids: Sequence[uuid.UUID],
    embedder: EmbeddingProvider,
    vector_index: VectorIndex,
    reranker: RerankerProvider | None = None,
    top_k: int = 5,
    candidate_k: int = 25,
    rrf_k: int = DEFAULT_RRF_K,
) -> RetrievalOutcome:
    """Run both retrievers over the accessible knowledge bases and fuse.

    ``knowledge_base_ids`` must already be the caller-accessible set (the API
    resolves it from memberships *before* calling); an empty set returns no
    candidates. Ordering is fully deterministic for identical inputs: fused
    scores tie-break by chunk id, reranked output tie-breaks by fused score
    then chunk id.
    """
    if top_k <= 0:
        msg = f"top_k must be positive, got {top_k}"
        raise ValueError(msg)
    if candidate_k <= 0:
        msg = f"candidate_k must be positive, got {candidate_k}"
        raise ValueError(msg)
    started = time.perf_counter()
    diagnostics: dict[str, Any] = {
        "query": query,
        "stages": {},
        "embedding_model": embedder.model,
        "reranker_model": reranker.model if reranker is not None else None,
    }
    kb_ids = list(dict.fromkeys(knowledge_base_ids))
    diagnostics["knowledge_base_ids"] = [str(kb_id) for kb_id in kb_ids]
    if not kb_ids:
        # No accessible knowledge base: no retrieval may run at all.
        diagnostics["stages"]["access"] = {"accessible_knowledge_bases": 0}
        diagnostics["took_ms"] = _elapsed_ms(started)
        return RetrievalOutcome(candidates=[], diagnostics=diagnostics)

    fts_hits = _timed(
        diagnostics, "fts", lambda: SQLiteFTSIndex(session).search(kb_ids, query, k=candidate_k)
    )
    vector_started = time.perf_counter()
    query_vector = embedder.embed_query(query)
    vector_hits: list[ScoredChunk] = []
    for kb_id in kb_ids:
        vector_hits.extend(vector_index.search(kb_id, query_vector, k=candidate_k))
    vector_hits.sort(key=lambda hit: hit.score, reverse=True)
    vector_hits = vector_hits[:candidate_k]
    diagnostics["stages"]["vector"] = {
        "candidates": len(vector_hits),
        "latency_ms": _elapsed_ms(vector_started),
    }

    fused = rrf_fuse(
        [[hit.chunk.id for hit in fts_hits], [hit.chunk.id for hit in vector_hits]],
        k=rrf_k,
    )
    # The rerank pool: best fused candidates first, stable under ties.
    pool = sorted(fused, key=lambda cid: (-fused[cid], str(cid)))[:candidate_k]

    rows = {
        chunk.id: (chunk, document)
        for chunk, document in session.execute(
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_(pool))
        )
    }
    fts_by_id = {hit.chunk.id: hit.score for hit in fts_hits}
    vector_by_id = {hit.chunk.id: hit.score for hit in vector_hits}

    rerank_started = time.perf_counter()
    rerank_scores: dict[uuid.UUID, float] = {}
    if reranker is not None and pool:
        texts = [rows[cid][0].text for cid in pool]
        scored = reranker.rerank(query, texts)
        if len(scored) != len(pool):
            msg = (
                f"reranker returned {len(scored)} scores for {len(pool)} documents"
            )
            raise ValueError(msg)
        rerank_scores = dict(zip(pool, scored, strict=True))
    diagnostics["stages"]["rerank"] = {
        "applied": reranker is not None,
        "candidates": len(pool),
        "latency_ms": _elapsed_ms(rerank_started),
    }

    if rerank_scores:
        final_order = sorted(
            pool, key=lambda cid: (-rerank_scores[cid], -fused[cid], str(cid))
        )
    else:
        final_order = pool
    candidates = [
        citation_candidate(
            rows[cid][0],
            rows[cid][1],
            fts_score=fts_by_id.get(cid),
            vector_score=vector_by_id.get(cid),
            rrf_score=fused[cid],
            rerank_score=rerank_scores.get(cid),
        )
        for cid in final_order[:top_k]
    ]
    diagnostics["stages"]["rrf"] = {
        "fused_candidates": len(fused),
        "rrf_k": rrf_k,
        "returned": len(candidates),
    }
    diagnostics["took_ms"] = _elapsed_ms(started)
    return RetrievalOutcome(candidates=candidates, diagnostics=diagnostics)


def _timed(diagnostics: dict[str, Any], stage: str, fn):
    started = time.perf_counter()
    result = fn()
    diagnostics["stages"][stage] = {
        "candidates": len(result),
        "latency_ms": _elapsed_ms(started),
    }
    return result


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)

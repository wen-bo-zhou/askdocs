"""Hybrid search endpoint: permission-safe retrieval over one knowledge base.

The permission dependency resolves before this handler runs, so by the time
``hybrid_search`` is called the caller's membership in the knowledge base's
workspace is proven. The retrieval service then receives exactly that one
knowledge-base id as the accessible set — candidates are filtered at the
store, never after the fact. Non-members get the same 404 as a missing id
(dependency behaviour, shared with every other route).

Every search records a ``QueryTrace`` with per-stage retrieval diagnostics in
the same transaction as the request, so a trace exists iff the search ran.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from askdocs.api.deps import (
    KnowledgeBaseContext,
    SessionDep,
    require_knowledge_base_role,
)
from askdocs.api.schemas import CitationResponse, SearchRequest, SearchResponse
from askdocs.indexing import SQLiteVectorIndex
from askdocs.providers import EmbeddingProvider, RerankerProvider
from askdocs.repositories.chat import QueryTraceRepository
from askdocs.retrieval import CitationCandidate, RetrievalOutcome, hybrid_search

router = APIRouter(tags=["search"])

MemberKnowledgeBaseDep = Annotated[
    KnowledgeBaseContext, Depends(require_knowledge_base_role())
]


def _citation_response(candidate: CitationCandidate) -> CitationResponse:
    return CitationResponse(
        chunk_id=candidate.chunk_id,
        document_id=candidate.document_id,
        knowledge_base_id=candidate.knowledge_base_id,
        filename=candidate.filename,
        ordinal=candidate.ordinal,
        text=candidate.text,
        heading=candidate.heading,
        heading_path=list(candidate.heading_path),
        page_start=candidate.page_start,
        page_end=candidate.page_end,
        score=candidate.final_score,
        fts_score=candidate.fts_score,
        vector_score=candidate.vector_score,
        rrf_score=candidate.rrf_score,
        rerank_score=candidate.rerank_score,
    )


@router.post(
    "/knowledge-bases/{knowledge_base_id}/search", response_model=SearchResponse
)
def search_knowledge_base(
    context: MemberKnowledgeBaseDep,
    session: SessionDep,
    request: Request,
    body: SearchRequest,
) -> SearchResponse:
    embedder: EmbeddingProvider = request.app.state.embedder
    reranker: RerankerProvider = request.app.state.reranker
    knowledge_base_id = context.knowledge_base.id

    outcome: RetrievalOutcome = hybrid_search(
        session,
        query=body.query,
        knowledge_base_ids=[knowledge_base_id],
        embedder=embedder,
        vector_index=SQLiteVectorIndex(session),
        reranker=reranker,
        top_k=body.top_k,
    )
    QueryTraceRepository(session).create(
        query=body.query,
        retrieval=outcome.diagnostics,
        model=reranker.model,
        latency_ms=outcome.diagnostics["took_ms"],
    )
    request.app.state.metrics.observe(
        "askdocs_retrieval_duration_seconds", outcome.diagnostics["took_ms"] / 1000
    )
    return SearchResponse(
        query=body.query,
        knowledge_base_id=knowledge_base_id,
        candidates=[_citation_response(c) for c in outcome.candidates],
        took_ms=outcome.diagnostics["took_ms"],
    )

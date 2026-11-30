"""Evaluation runner: seed a scratch corpus, replay cases per configuration.

The harness is end-to-end on purpose: corpus documents go through the real
ingestion pipeline (markdown parsing, structure-aware chunking, embedding),
and every question is answered by the same components production chat uses —
``hybrid_search``, ``should_refuse``, ``build_prompt``, ``cited_indices``.
What varies between the three configurations is only the retrieval strategy:

* ``pure-vector`` — cosine over chunk embeddings only;
* ``hybrid`` — FTS5/BM25 + vector, fused with RRF, no reranker;
* ``hybrid+rerank`` — hybrid, then the reranker re-orders the fused pool.

Two constants mirror production: retrieval fetches 10 candidates (MRR@10
needs ten ranks) and the answer context is the top 5 (``chat_top_k``), so
refusal and citation metrics see exactly what a real answer would see.

Refusal gate calibration: ``should_refuse`` compares the top candidate's
final score against one threshold, but the three configurations score on
different scales (cosine vs RRF vs rerank). To keep the gate comparable, the
configured reranker scores every configuration's candidates as the *evidence
score*; only ``hybrid+rerank`` additionally lets it reorder results. One
threshold (``chat_min_evidence_score``) then means the same thing everywhere.

The answer generator is a deterministic citing double: it cites every
evidence block it is shown, and the citations are extracted by the real
``cited_indices`` — so citation hit rate measures whether the retrieved
context contained the expected source, through the production code path.
"""

import hashlib
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from askdocs.chat import build_prompt, cited_indices, should_refuse
from askdocs.db import Database
from askdocs.evaluation.dataset import CorpusDocument, DatasetError, EvalCase
from askdocs.evaluation.metrics import (
    CaseResult,
    ConfigSummary,
    RankedItem,
    citation_hit,
    first_relevant_rank,
    recall_at_k,
    reciprocal_rank_at_k,
    refusal_correct,
    summarize,
)
from askdocs.indexing import SQLiteVectorIndex
from askdocs.ingestion import INGEST_JOB_TYPE, handle_ingest_document
from askdocs.models import (
    Chunk,
    Document,
    DocumentStatus,
    Job,
    KnowledgeBase,
    Workspace,
)
from askdocs.providers import (
    ChatMessage,
    EmbeddingProvider,
    FakeEmbeddingProvider,
    FakeRerankerProvider,
    LLMProvider,
    RerankerProvider,
)
from askdocs.retrieval import CitationCandidate, citation_candidate, hybrid_search
from askdocs.storage import LocalFileStorage

CONFIG_PURE_VECTOR = "pure-vector"
CONFIG_HYBRID = "hybrid"
CONFIG_HYBRID_RERANK = "hybrid+rerank"
ALL_CONFIGS = (CONFIG_PURE_VECTOR, CONFIG_HYBRID, CONFIG_HYBRID_RERANK)

RETRIEVE_K = 10
ANSWER_CONTEXT_K = 5


class EvidenceCitingLLM(LLMProvider):
    """Deterministic answer generator for evaluation: cites all evidence.

    It counts the numbered evidence blocks in the prompt built by
    ``build_prompt`` and references every one of them, so the citations the
    harness measures come out of the real ``cited_indices`` extraction —
    the metric reflects retrieval quality, not a model's citing mood.
    """

    model = "eval-citing-llm-v1"

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        count = user.count("(source: ")
        if count == 0:
            return "No evidence was provided."
        citations = " ".join(f"[{index}]" for index in range(1, count + 1))
        return (
            "Based on the knowledge base evidence "
            f"{citations}, the cited sources answer the question."
        )


@dataclass(frozen=True)
class CorpusStats:
    knowledge_bases: int
    documents: int
    chunks: int


@dataclass(frozen=True)
class EvaluationReport:
    generated_at: str
    dataset_name: str
    min_evidence_score: float
    corpus: CorpusStats
    summaries: tuple[ConfigSummary, ...]
    results: tuple[CaseResult, ...]


def run_evaluation(
    *,
    cases: Sequence[EvalCase],
    corpus: Sequence[CorpusDocument],
    configs: Sequence[str] = ALL_CONFIGS,
    min_evidence_score: float = 0.1,
    dataset_name: str = "dataset",
    embedding_provider: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
) -> EvaluationReport:
    """Run every case under every configuration against a scratch database."""
    unknown = sorted(set(configs) - set(ALL_CONFIGS))
    if unknown:
        msg = f"unknown configurations: {', '.join(unknown)}; available: {', '.join(ALL_CONFIGS)}"
        raise ValueError(msg)
    if not configs:
        msg = "at least one configuration is required"
        raise ValueError(msg)
    embedder = embedding_provider or FakeEmbeddingProvider()
    gate_reranker = reranker or FakeRerankerProvider()
    llm = EvidenceCitingLLM()

    with tempfile.TemporaryDirectory(prefix="askdocs-eval-") as tmp_dir:
        storage = LocalFileStorage(tmp_dir)
        database = Database("sqlite://")
        database.create_all()
        try:
            with database.session_scope() as session:
                kb_ids, stats = _seed_corpus(session, corpus, storage, embedder)
                _validate_cases(cases, kb_ids)
                results = [
                    _run_case(
                        session,
                        case,
                        kb_ids[case.knowledge_base],
                        config,
                        embedder=embedder,
                        reranker=gate_reranker,
                        llm=llm,
                        min_evidence_score=min_evidence_score,
                    )
                    for config in configs
                    for case in cases
                ]
        finally:
            database.dispose()

    return EvaluationReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dataset_name=dataset_name,
        min_evidence_score=min_evidence_score,
        corpus=stats,
        summaries=tuple(
            summarize(config, [r for r in results if r.config == config])
            for config in configs
        ),
        results=tuple(results),
    )


def _seed_corpus(
    session: Session,
    corpus: Sequence[CorpusDocument],
    storage: LocalFileStorage,
    embedder: EmbeddingProvider,
) -> tuple[dict[str, uuid.UUID], CorpusStats]:
    """Ingest the corpus through the real pipeline (parse → chunk → embed)."""
    if not corpus:
        raise DatasetError("the corpus is empty")
    workspace = Workspace(name="Evaluation", slug="evaluation")
    session.add(workspace)
    session.flush()
    kbs: dict[str, KnowledgeBase] = {}
    for entry in corpus:
        if entry.knowledge_base not in kbs:
            kb = KnowledgeBase(workspace_id=workspace.id, name=entry.knowledge_base)
            session.add(kb)
            session.flush()
            kbs[entry.knowledge_base] = kb
    for entry in corpus:
        kb = kbs[entry.knowledge_base]
        data = entry.content.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        storage_path = f"{kb.id}/{digest}.md"
        storage.save(storage_path, data)
        document = Document(
            knowledge_base_id=kb.id,
            filename=entry.filename,
            content_type="text/markdown",
            size_bytes=len(data),
            sha256=digest,
            storage_path=storage_path,
            status=DocumentStatus.UPLOADED,
        )
        session.add(document)
        session.flush()
        # A transient job is enough: the handler reads only the payload, and
        # running it inline keeps seeding in the same transaction as the
        # queries that follow.
        job = Job(type=INGEST_JOB_TYPE, payload={"document_id": str(document.id)})
        handle_ingest_document(session, job, storage=storage, embedding_provider=embedder)
    chunk_count = session.scalar(select(func.count()).select_from(Chunk)) or 0
    return (
        {name: kb.id for name, kb in kbs.items()},
        CorpusStats(knowledge_bases=len(kbs), documents=len(corpus), chunks=chunk_count),
    )


def _validate_cases(cases: Sequence[EvalCase], kb_ids: dict[str, uuid.UUID]) -> None:
    if not cases:
        raise DatasetError("the dataset has no cases")
    for case in cases:
        if case.knowledge_base not in kb_ids:
            raise DatasetError(
                f"case {case.id!r} names knowledge base {case.knowledge_base!r}, "
                f"which the corpus does not define (available: {', '.join(sorted(kb_ids))})"
            )


def _retrieve(
    session: Session,
    *,
    config: str,
    query: str,
    kb_id: uuid.UUID,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
) -> list[CitationCandidate]:
    """Ranked candidates for one configuration, reranker-scored as evidence gate."""
    if config == CONFIG_PURE_VECTOR:
        hits = SQLiteVectorIndex(session).search(kb_id, embedder.embed_query(query), k=RETRIEVE_K)
        documents = {
            document.id: document
            for document in session.scalars(
                select(Document).where(Document.id.in_({h.chunk.document_id for h in hits}))
            )
        } if hits else {}
        gate_scores = reranker.rerank(query, [h.chunk.text for h in hits]) if hits else []
        candidates = [
            citation_candidate(
                hit.chunk,
                documents[hit.chunk.document_id],
                fts_score=None,
                vector_score=hit.score,
                rrf_score=hit.score,
                rerank_score=gate,
            )
            for hit, gate in zip(hits, gate_scores, strict=True)
        ]
        return candidates[:RETRIEVE_K]
    outcome = hybrid_search(
        session,
        query=query,
        knowledge_base_ids=[kb_id],
        embedder=embedder,
        vector_index=SQLiteVectorIndex(session),
        reranker=reranker if config == CONFIG_HYBRID_RERANK else None,
        top_k=RETRIEVE_K,
    )
    candidates = outcome.candidates
    if config == CONFIG_HYBRID and candidates:
        # Score with the reranker without letting it reorder: the score is the
        # uniform refusal-gate evidence measure (see module docstring).
        gate_scores = reranker.rerank(query, [c.text for c in candidates])
        candidates = [
            replace(candidate, rerank_score=gate)
            for candidate, gate in zip(candidates, gate_scores, strict=True)
        ]
    return candidates


def _run_case(
    session: Session,
    case: EvalCase,
    kb_id: uuid.UUID,
    config: str,
    *,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider,
    llm: LLMProvider,
    min_evidence_score: float,
) -> CaseResult:
    candidates = _retrieve(
        session, config=config, query=case.question, kb_id=kb_id,
        embedder=embedder, reranker=reranker,
    )
    items = [RankedItem(document=c.filename, text=c.text) for c in candidates]
    recall = reciprocal = rank = None
    if case.answerable:
        recall = recall_at_k(items, case.expectations, k=5)
        reciprocal = reciprocal_rank_at_k(items, case.expectations, k=10)
        rank = first_relevant_rank(items, case.expectations)

    context = candidates[:ANSWER_CONTEXT_K]
    refused = should_refuse(context, min_evidence_score=min_evidence_score)
    hit = None
    if not refused:
        answer = llm.generate(build_prompt(case.question, context))
        cited = [
            RankedItem(document=context[index - 1].filename, text=context[index - 1].text)
            for index in cited_indices(answer, len(context))
        ]
        if case.answerable:
            hit = citation_hit(cited, case.expectations)

    return CaseResult(
        case_id=case.id,
        config=config,
        answerable=case.answerable,
        refused=refused,
        refusal_correct=refusal_correct(refused=refused, answerable=case.answerable),
        recall_at_5=recall,
        reciprocal_rank=reciprocal,
        first_relevant_rank=rank,
        answered=not refused,
        citation_hit=hit,
        candidates=len(candidates),
    )

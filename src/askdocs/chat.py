"""Chat orchestration: query rewrite → retrieval → gated answer → citations.

One user question flows through here as a stream of typed events (the API
layer serialises them as SSE):

1. ``meta`` — ids and the rewritten query, before any model work.
2. ``retrieval`` — the numbered evidence candidates the answer may cite.
3. ``delta`` (one or more) — answer text as it is generated. A refusal is
   also streamed as a delta, so clients render it like any other answer.
4. ``completed`` — the persisted assistant message: full content, the
   citations actually referenced in the text, and the refusal flag.

Refusal is a first-class outcome, not an error: when retrieval finds no
candidates, or the best candidate's final score is below the configured
threshold, the service answers with ``REFUSAL_MESSAGE`` and never calls the
LLM — the model cannot hallucinate an answer it was never asked for.

Persistence is two transactions on purpose: the user message and retrieval
commit before streaming starts (a client disconnect mid-stream must not lose
the question), and the assistant message + citations + query trace commit
after the last delta (a half-streamed answer is never persisted).

Citation contract: candidates are numbered 1..N in retrieval order — the
same numbers the prompt shows the model and the ``retrieval`` event shows
the client. ``[n]`` markers in the answer text resolve against exactly that
numbering, and out-of-range markers are dropped, so a persisted citation
always points at a real candidate.
"""

import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from askdocs.chunking import estimate_tokens
from askdocs.db import Database
from askdocs.indexing import SQLiteVectorIndex
from askdocs.models import Conversation, Message, MessageRole
from askdocs.observability import MetricsRegistry
from askdocs.providers import (
    ChatMessage,
    EmbeddingProvider,
    LLMProvider,
    RerankerProvider,
)
from askdocs.repositories.chat import MessageRepository, QueryTraceRepository
from askdocs.retrieval import CitationCandidate, hybrid_search

REFUSAL_MESSAGE = (
    "I don't have enough evidence in this knowledge base to answer that "
    "question reliably, so I won't guess. Try rephrasing, or add documents "
    "that cover this topic."
)

# Snippets in persisted citations are for display; the full chunk text stays
# on the chunk row the citation points at.
_SNIPPET_CHARS = 200

_CITATION_RE = re.compile(r"\[(\d{1,3})\]")

# Pronouns/demonstratives that make a follow-up question unanswerable without
# its conversational context — the cue for the rule-based rewriter to pull the
# previous user question in. English word-boundary forms plus common Chinese
# demonstratives (no word boundaries in CJK, so plain substring match).
_ANAPHORA_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|he|she|there)\b|[它这那该其此]",
    re.IGNORECASE,
)

SYSTEM_PROMPT = (
    "You are AskDocs, an enterprise knowledge-base assistant. Answer the "
    "question using ONLY the numbered evidence excerpts provided. Cite every "
    "claim with the number of the excerpt it comes from, in square brackets — "
    "for example [1] or [2]. If the evidence does not contain the answer, say "
    "that you do not know; never invent facts."
)


@dataclass(frozen=True)
class RewrittenQuery:
    """The query actually sent to retrieval, and whether rewriting changed it."""

    original: str
    text: str
    applied: bool


class QueryRewriter(ABC):
    """Turns a conversational follow-up into a standalone search query.

    Implementations: ``RuleBasedQueryRewriter`` (local dev), an LLM-backed
    rewriter in production — same contract, resolved once per request.
    """

    @abstractmethod
    def rewrite(self, query: str, history: Sequence[Message]) -> RewrittenQuery:
        """Rewrite ``query`` given prior conversation ``history`` (chronological,
        not including ``query`` itself). Must be deterministic for identical
        inputs."""


class RuleBasedQueryRewriter(QueryRewriter):
    """Deterministic contextual rewrite, no model call.

    Normalises whitespace; when the question contains an anaphora cue ("it",
    "这个", …) and a previous user question exists, prepends that question so
    the retrievers see the missing context. Deliberately conservative: a
    question without a cue is passed through untouched.
    """

    def rewrite(self, query: str, history: Sequence[Message]) -> RewrittenQuery:
        normalized = " ".join(query.split())
        previous = next(
            (m.content for m in reversed(history) if m.role == MessageRole.USER),
            None,
        )
        if previous and _ANAPHORA_RE.search(normalized):
            combined = f"{' '.join(previous.split())} {normalized}"
            return RewrittenQuery(original=query, text=combined, applied=True)
        return RewrittenQuery(original=query, text=normalized, applied=normalized != query)


def build_prompt(question: str, candidates: Sequence[CitationCandidate]) -> list[ChatMessage]:
    """Assemble the grounded-answer prompt. Evidence numbering here is THE
    citation numbering — 1-based, retrieval order — everywhere else."""
    blocks = []
    for index, candidate in enumerate(candidates, start=1):
        location = candidate.filename
        if candidate.heading:
            location += f" — {candidate.heading}"
        if candidate.page_start is not None:
            pages = f"p.{candidate.page_start}"
            if candidate.page_end is not None and candidate.page_end != candidate.page_start:
                pages += f"-{candidate.page_end}"
            location += f" ({pages})"
        blocks.append(f"[{index}] (source: {location})\n{candidate.text}")
    user = (
        "Evidence:\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n\n"
        + "Answer with citations:"
    )
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user),
    ]


def cited_indices(answer: str, candidate_count: int) -> list[int]:
    """The 1-based candidate numbers the answer actually references, ascending,
    deduplicated, out-of-range markers dropped."""
    found = {
        int(match.group(1))
        for match in _CITATION_RE.finditer(answer)
        if 1 <= int(match.group(1)) <= candidate_count
    }
    return sorted(found)


def citation_payload(index: int, candidate: CitationCandidate) -> dict[str, Any]:
    """The persisted citation record for candidate ``index`` (1-based)."""
    return {
        "index": index,
        "chunk_id": str(candidate.chunk_id),
        "document_id": str(candidate.document_id),
        "knowledge_base_id": str(candidate.knowledge_base_id),
        "filename": candidate.filename,
        "heading": candidate.heading,
        "page_start": candidate.page_start,
        "page_end": candidate.page_end,
        "snippet": candidate.text[:_SNIPPET_CHARS],
        "score": candidate.final_score,
    }


def _candidate_event_payload(index: int, candidate: CitationCandidate) -> dict[str, Any]:
    payload = citation_payload(index, candidate)
    payload["text"] = candidate.text
    payload["rrf_score"] = candidate.rrf_score
    payload["rerank_score"] = candidate.rerank_score
    return payload


def should_refuse(
    candidates: Sequence[CitationCandidate], *, min_evidence_score: float
) -> bool:
    """The evidence gate: no candidates at all, or the best candidate below
    the configured score threshold, means the model is never called."""
    if not candidates:
        return True
    return candidates[0].final_score < min_evidence_score


def stream_chat_events(
    database: Database,
    *,
    conversation_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    query: str,
    embedder: EmbeddingProvider,
    reranker: RerankerProvider | None,
    llm: LLMProvider,
    rewriter: QueryRewriter,
    top_k: int,
    min_evidence_score: float,
    metrics: MetricsRegistry | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Run one question end-to-end, yielding ``(event, data)`` pairs.

    The caller must already have proven the user's access to the knowledge
    base (the API resolves that in dependencies before this runs); the
    accessible set passed to retrieval is exactly this one knowledge base.
    """
    started = time.perf_counter()

    # Transaction 1: rewrite, retrieve, persist the question. Committed before
    # streaming so the question survives a client disconnect mid-answer.
    with database.session_scope() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            msg = f"conversation {conversation_id} disappeared mid-request"
            raise LookupError(msg)
        history = MessageRepository(session).list_for_conversation(conversation_id)
        rewrite = rewriter.rewrite(query, history)
        outcome = hybrid_search(
            session,
            query=rewrite.text,
            knowledge_base_ids=[knowledge_base_id],
            embedder=embedder,
            vector_index=SQLiteVectorIndex(session),
            reranker=reranker,
            top_k=top_k,
        )
        user_message = MessageRepository(session).create(
            conversation=conversation, role=MessageRole.USER, content=query
        )
        if not conversation.title:
            conversation.title = query[:80]
        user_message_id = user_message.id

    candidates = outcome.candidates
    refused = should_refuse(candidates, min_evidence_score=min_evidence_score)

    if metrics is not None:
        metrics.observe(
            "askdocs_retrieval_duration_seconds", outcome.diagnostics["took_ms"] / 1000
        )
        if refused:
            metrics.increment("askdocs_chat_refusals_total")

    yield "meta", {
        "conversation_id": str(conversation_id),
        "user_message_id": str(user_message_id),
        "query": query,
        "rewritten_query": rewrite.text,
        "rewrite_applied": rewrite.applied,
    }
    yield "retrieval", {
        "candidates": [
            _candidate_event_payload(index, candidate)
            for index, candidate in enumerate(candidates, start=1)
        ],
        "refused": refused,
    }

    if refused:
        answer = REFUSAL_MESSAGE
        yield "delta", {"text": answer}
    else:
        prompt = build_prompt(rewrite.text, candidates)
        parts: list[str] = []
        for piece in llm.stream(prompt):
            parts.append(piece)
            yield "delta", {"text": piece}
        answer = "".join(parts)
        if metrics is not None:
            # Token usage is estimated locally (deterministic estimate_tokens)
            # until a provider adapter reports real usage from the API.
            metrics.increment(
                "askdocs_llm_tokens_total",
                sum(estimate_tokens(message.content) for message in prompt),
                model=llm.model,
                kind="prompt",
            )
            metrics.increment(
                "askdocs_llm_tokens_total",
                estimate_tokens(answer),
                model=llm.model,
                kind="completion",
            )

    citations = (
        []
        if refused
        else [
            citation_payload(index, candidates[index - 1])
            for index in cited_indices(answer, len(candidates))
        ]
    )

    # Transaction 2: the finished answer, its citations, and the query trace.
    with database.session_scope() as session:
        conversation = session.get(Conversation, conversation_id)
        assistant_message = MessageRepository(session).create(
            conversation=conversation,
            role=MessageRole.ASSISTANT,
            content=answer,
            citations=citations,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        QueryTraceRepository(session).create(
            query=query,
            conversation_id=conversation_id,
            message_id=assistant_message.id,
            retrieval={
                **outcome.diagnostics,
                "rewritten_query": rewrite.text,
                "refused": refused,
            },
            model=llm.model,
            latency_ms=latency_ms,
        )
        assistant_message_id = assistant_message.id

    yield "completed", {
        "conversation_id": str(conversation_id),
        "message_id": str(assistant_message_id),
        "content": answer,
        "citations": citations,
        "refused": refused,
        "took_ms": latency_ms,
    }


__all__ = [
    "REFUSAL_MESSAGE",
    "SYSTEM_PROMPT",
    "QueryRewriter",
    "RewrittenQuery",
    "RuleBasedQueryRewriter",
    "build_prompt",
    "citation_payload",
    "cited_indices",
    "should_refuse",
    "stream_chat_events",
]

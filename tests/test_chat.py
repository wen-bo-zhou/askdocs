"""S09 chat service unit tests: rewrite rules, citation mapping, refusal gate.

These cover the pure decision logic of ``askdocs.chat``; the end-to-end event
stream (SSE order, persistence, permissions) lives in
``test_conversations_api.py``.
"""

import dataclasses
import uuid

from askdocs.chat import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    RuleBasedQueryRewriter,
    build_prompt,
    citation_payload,
    cited_indices,
    should_refuse,
)
from askdocs.models import Message, MessageRole
from askdocs.retrieval import CitationCandidate


def _candidate(
    *, text: str = "chunk text", rrf: float = 0.03, rerank: float | None = 0.5
) -> CitationCandidate:
    return CitationCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        knowledge_base_id=uuid.uuid4(),
        filename="handbook.md",
        ordinal=0,
        text=text,
        heading="Password policy",
        heading_path=("Guide", "Password policy"),
        page_start=3,
        page_end=4,
        fts_score=1.0,
        vector_score=0.9,
        rrf_score=rrf,
        rerank_score=rerank,
    )


def _message(role: MessageRole, content: str) -> Message:
    return Message(role=role, content=content, citations=[])


# --------------------------------------------------------------------------
# RuleBasedQueryRewriter
# --------------------------------------------------------------------------


def test_rewriter_normalizes_whitespace() -> None:
    result = RuleBasedQueryRewriter().rewrite("  reset   my\npassword ", [])
    assert result.text == "reset my password"
    assert result.applied is True  # normalisation counts as a change
    assert result.original == "  reset   my\npassword "


def test_rewriter_passes_clear_questions_through() -> None:
    history = [_message(MessageRole.USER, "What is the meal allowance?")]
    result = RuleBasedQueryRewriter().rewrite("what is the per diem", history)
    assert result.text == "what is the per diem"
    assert result.applied is False


def test_rewriter_expands_anaphora_with_previous_user_question() -> None:
    history = [
        _message(MessageRole.USER, "How do I reset my password?"),
        _message(MessageRole.ASSISTANT, "From the identity portal [1]."),
    ]
    result = RuleBasedQueryRewriter().rewrite("and where do I do it?", history)
    assert result.applied is True
    assert result.text == "How do I reset my password? and where do I do it?"


def test_rewriter_uses_the_latest_user_question_not_assistant_text() -> None:
    history = [
        _message(MessageRole.USER, "first question"),
        _message(MessageRole.ASSISTANT, "an answer mentioning zebras"),
        _message(MessageRole.USER, "second question"),
        _message(MessageRole.ASSISTANT, "another answer"),
    ]
    result = RuleBasedQueryRewriter().rewrite("tell me more about that", history)
    assert result.text == "second question tell me more about that"


def test_rewriter_anaphora_without_history_stays_untouched() -> None:
    result = RuleBasedQueryRewriter().rewrite("what is it about?", [])
    assert result.text == "what is it about?"
    assert result.applied is False


def test_rewriter_detects_chinese_demonstratives() -> None:
    history = [_message(MessageRole.USER, "如何重置密码")]
    result = RuleBasedQueryRewriter().rewrite("这个在哪里配置", history)
    assert result.applied is True
    assert result.text == "如何重置密码 这个在哪里配置"


# --------------------------------------------------------------------------
# cited_indices
# --------------------------------------------------------------------------


def test_cited_indices_extracts_sorted_unique_in_range() -> None:
    assert cited_indices("per [2] and [1], also [2] again", 3) == [1, 2]


def test_cited_indices_drops_out_of_range_and_zero() -> None:
    assert cited_indices("bogus [0], [7], and real [1]", 2) == [1]
    assert cited_indices("no markers at all", 3) == []
    assert cited_indices("[1]", 0) == []


# --------------------------------------------------------------------------
# build_prompt
# --------------------------------------------------------------------------


def test_build_prompt_numbers_evidence_in_retrieval_order() -> None:
    candidates = [
        _candidate(text="alpha evidence"),
        _candidate(text="beta evidence"),
    ]
    messages = build_prompt("the question?", candidates)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[0].content == SYSTEM_PROMPT
    user = messages[1].content
    assert user.index("[1]") < user.index("alpha evidence") < user.index("[2]")
    assert "[2]" in user and "beta evidence" in user
    assert "Question: the question?" in user
    # Source locations give the model citable provenance.
    assert "handbook.md" in user and "Password policy" in user and "p.3-4" in user


def test_build_prompt_single_page_location() -> None:
    candidate = dataclasses.replace(_candidate(), page_start=3, page_end=3)
    user = build_prompt("q", [candidate])[1].content
    assert "(p.3)" in user


# --------------------------------------------------------------------------
# should_refuse
# --------------------------------------------------------------------------


def test_should_refuse_on_no_candidates() -> None:
    assert should_refuse([], min_evidence_score=0.1) is True


def test_should_refuse_below_threshold_only() -> None:
    weak = _candidate(rerank=0.05)
    strong = _candidate(rerank=0.5)
    assert should_refuse([weak], min_evidence_score=0.1) is True
    assert should_refuse([strong, weak], min_evidence_score=0.1) is False
    # Exactly at the threshold is enough evidence.
    at = _candidate(rerank=0.1)
    assert should_refuse([at], min_evidence_score=0.1) is False


def test_should_refuse_uses_rrf_score_without_reranker() -> None:
    no_rerank = _candidate(rrf=0.001, rerank=None)
    assert no_rerank.final_score == no_rerank.rrf_score
    assert should_refuse([no_rerank], min_evidence_score=0.1) is True


# --------------------------------------------------------------------------
# citation_payload
# --------------------------------------------------------------------------


def test_citation_payload_points_at_the_candidate() -> None:
    candidate = _candidate(text="x" * 500)
    payload = citation_payload(2, candidate)
    assert payload["index"] == 2
    assert payload["chunk_id"] == str(candidate.chunk_id)
    assert payload["document_id"] == str(candidate.document_id)
    assert payload["filename"] == "handbook.md"
    assert payload["heading"] == "Password policy"
    assert payload["page_start"] == 3 and payload["page_end"] == 4
    assert payload["score"] == candidate.final_score
    assert len(payload["snippet"]) == 200  # display snippet, not the full chunk


def test_refusal_message_is_stable_and_honest() -> None:
    assert "evidence" in REFUSAL_MESSAGE
    assert "guess" in REFUSAL_MESSAGE

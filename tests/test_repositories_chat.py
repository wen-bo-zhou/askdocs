"""Repository tests: conversations, messages, query traces."""

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from askdocs.models import Message, MessageRole, User
from askdocs.repositories import (
    ConversationRepository,
    KnowledgeBaseRepository,
    MessageRepository,
    QueryTraceRepository,
    UserRepository,
    WorkspaceRepository,
)


@pytest.fixture
def user(session: Session) -> User:
    return UserRepository(session).create(
        email="u@example.com", display_name="U", password_hash="h"
    )


@pytest.fixture
def knowledge_base(session: Session, user: User):
    workspace = WorkspaceRepository(session).create(name="W", slug="w", owner=user)
    return KnowledgeBaseRepository(session).create(workspace=workspace, name="KB")


@pytest.fixture
def conversations(session: Session) -> ConversationRepository:
    return ConversationRepository(session)


@pytest.fixture
def messages(session: Session) -> MessageRepository:
    return MessageRepository(session)


def test_conversation_crud(
    session: Session, user: User, knowledge_base, conversations: ConversationRepository
) -> None:
    conversation = conversations.create(knowledge_base=knowledge_base, user=user, title="Setup")

    assert conversations.get(conversation.id).title == "Setup"
    assert [c.id for c in conversations.list_for_user(user.id)] == [conversation.id]
    assert (
        conversations.list_for_user(user.id, knowledge_base_id=knowledge_base.id)[0].id
        == conversation.id
    )

    conversations.delete(conversation)
    assert conversations.get(conversation.id) is None


def test_message_crud_and_citations_roundtrip(
    session: Session, user: User, knowledge_base, conversations, messages
) -> None:
    conversation = conversations.create(knowledge_base=knowledge_base, user=user)
    messages.create(conversation=conversation, role=MessageRole.USER, content="How do I deploy?")
    citations = [{"document_id": "abc", "chunk_ordinal": 2, "score": 0.91}]
    messages.create(
        conversation=conversation,
        role=MessageRole.ASSISTANT,
        content="Run the deploy script.",
        citations=citations,
    )

    listed = messages.list_for_conversation(conversation.id)
    assert [m.role for m in listed] == [MessageRole.USER, MessageRole.ASSISTANT]
    assert listed[0].citations == []
    assert listed[1].citations == citations


def test_delete_conversation_cascades_messages(
    session: Session, user: User, knowledge_base, conversations, messages
) -> None:
    conversation = conversations.create(knowledge_base=knowledge_base, user=user)
    messages.create(conversation=conversation, role=MessageRole.USER, content="hi")

    conversations.delete(conversation)

    assert session.scalar(select(func.count()).select_from(Message)) == 0


def test_query_trace_survives_conversation_delete_with_null_links(
    session: Session, user: User, knowledge_base, conversations, messages
) -> None:
    """Traces are observability data: SET NULL keeps them when the chat goes away."""
    conversation = conversations.create(knowledge_base=knowledge_base, user=user)
    message = messages.create(
        conversation=conversation, role=MessageRole.ASSISTANT, content="answer"
    )
    traces = QueryTraceRepository(session)
    trace = traces.create(
        query="how to deploy",
        conversation_id=conversation.id,
        message_id=message.id,
        retrieval={"candidates": 12, "reranked": 5},
        model="fake-llm",
        latency_ms=42,
    )

    conversations.delete(conversation)
    session.expire_all()

    survivor = traces.get(trace.id)
    assert survivor is not None
    assert survivor.conversation_id is None
    assert survivor.message_id is None
    assert survivor.retrieval == {"candidates": 12, "reranked": 5}


def test_query_trace_listing(
    session: Session, user: User, knowledge_base, conversations
) -> None:
    conversation = conversations.create(knowledge_base=knowledge_base, user=user)
    traces = QueryTraceRepository(session)
    traces.create(query="q1", conversation_id=conversation.id)
    traces.create(query="q2", conversation_id=conversation.id)
    traces.create(query="unrelated")

    listed = traces.list_for_conversation(conversation.id)
    assert [t.query for t in listed] == ["q1", "q2"]

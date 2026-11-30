"""Repositories for conversations, messages, and query traces."""

import uuid
from typing import Any

from sqlalchemy import select

from askdocs.models import (
    Conversation,
    KnowledgeBase,
    Message,
    MessageRole,
    QueryTrace,
    User,
)
from askdocs.repositories.base import Repository


class ConversationRepository(Repository[Conversation]):
    model = Conversation

    def create(
        self, *, knowledge_base: KnowledgeBase, user: User, title: str = ""
    ) -> Conversation:
        return self.add(
            Conversation(knowledge_base_id=knowledge_base.id, user_id=user.id, title=title)
        )

    def list_for_user(
        self,
        user_id: uuid.UUID,
        *,
        knowledge_base_id: uuid.UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Conversation]:
        stmt = select(Conversation).where(Conversation.user_id == user_id)
        if knowledge_base_id is not None:
            stmt = stmt.where(Conversation.knowledge_base_id == knowledge_base_id)
        stmt = stmt.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))


class MessageRepository(Repository[Message]):
    model = Message

    def create(
        self,
        *,
        conversation: Conversation,
        role: MessageRole,
        content: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> Message:
        return self.add(
            Message(
                conversation_id=conversation.id,
                role=role,
                content=content,
                citations=citations or [],
            )
        )

    def list_for_conversation(
        self, conversation_id: uuid.UUID, *, limit: int = 200, offset: int = 0
    ) -> list[Message]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))


class QueryTraceRepository(Repository[QueryTrace]):
    model = QueryTrace

    def create(
        self,
        *,
        query: str,
        conversation_id: uuid.UUID | None = None,
        message_id: uuid.UUID | None = None,
        retrieval: dict[str, Any] | None = None,
        model: str | None = None,
        latency_ms: int | None = None,
    ) -> QueryTrace:
        return self.add(
            QueryTrace(
                query=query,
                conversation_id=conversation_id,
                message_id=message_id,
                retrieval=retrieval or {},
                model=model,
                latency_ms=latency_ms,
            )
        )

    def list_for_conversation(
        self, conversation_id: uuid.UUID, *, limit: int = 100, offset: int = 0
    ) -> list[QueryTrace]:
        stmt = (
            select(QueryTrace)
            .where(QueryTrace.conversation_id == conversation_id)
            .order_by(QueryTrace.created_at)
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))

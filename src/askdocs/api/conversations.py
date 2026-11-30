"""Conversation and streaming-answer endpoints.

Permissions mirror the rest of the API: creating or listing conversations in
a knowledge base goes through ``require_knowledge_base_role`` (non-members
get the missing-id 404), and everything addressed by conversation id goes
through ``require_conversation_owner`` — a conversation is private to its
creator and dies (404) with the creator's workspace membership.

``POST /conversations/{id}/messages`` answers with a Server-Sent Events
stream (``text/event-stream``). Frame format:

    event: <meta|retrieval|delta|completed|error>
    data: <one JSON object>

The event sequence is ``meta`` → ``retrieval`` → one or more ``delta`` →
``completed``; ``error`` replaces the tail if the LLM provider fails
mid-stream. All permission and validation failures happen in dependencies,
*before* the stream opens, so they are ordinary JSON error responses.
"""

import json
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from askdocs.api.deps import (
    ConversationContext,
    KnowledgeBaseContext,
    SessionDep,
    require_conversation_owner,
    require_knowledge_base_role,
)
from askdocs.api.schemas import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationResponse,
    MessageCreateRequest,
    MessageResponse,
)
from askdocs.chat import RuleBasedQueryRewriter, stream_chat_events
from askdocs.providers import ProviderError
from askdocs.repositories.chat import ConversationRepository, MessageRepository

router = APIRouter(tags=["chat"])

MemberKnowledgeBaseDep = Annotated[
    KnowledgeBaseContext, Depends(require_knowledge_base_role())
]
OwnedConversationDep = Annotated[
    ConversationContext, Depends(require_conversation_owner())
]

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def format_sse(event: str, data: dict[str, Any]) -> str:
    """One SSE frame: event name + a single JSON data line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/knowledge-bases/{knowledge_base_id}/conversations",
    response_model=ConversationResponse,
    status_code=201,
)
def create_conversation(
    context: MemberKnowledgeBaseDep,
    session: SessionDep,
    body: ConversationCreateRequest,
) -> ConversationResponse:
    conversation = ConversationRepository(session).create(
        knowledge_base=context.knowledge_base,
        user=context.user,
        title=body.title,
    )
    return ConversationResponse.model_validate(conversation)


@router.get(
    "/knowledge-bases/{knowledge_base_id}/conversations",
    response_model=list[ConversationResponse],
)
def list_conversations(
    context: MemberKnowledgeBaseDep, session: SessionDep
) -> list[ConversationResponse]:
    conversations = ConversationRepository(session).list_for_user(
        context.user.id, knowledge_base_id=context.knowledge_base.id
    )
    return [ConversationResponse.model_validate(c) for c in conversations]


@router.get(
    "/conversations/{conversation_id}", response_model=ConversationDetailResponse
)
def get_conversation(
    context: OwnedConversationDep, session: SessionDep
) -> ConversationDetailResponse:
    messages = MessageRepository(session).list_for_conversation(
        context.conversation.id
    )
    return ConversationDetailResponse(
        **ConversationResponse.model_validate(context.conversation).model_dump(),
        messages=[MessageResponse.model_validate(m) for m in messages],
    )


@router.post("/conversations/{conversation_id}/messages")
def post_message(
    context: OwnedConversationDep, request: Request, body: MessageCreateRequest
) -> StreamingResponse:
    """Ask a question; the answer streams back as SSE (see module docstring)."""
    app = request.app
    settings = app.state.settings
    database = app.state.db

    def event_stream() -> Iterator[str]:
        events = stream_chat_events(
            database,
            conversation_id=context.conversation.id,
            knowledge_base_id=context.knowledge_base.id,
            query=body.content,
            embedder=app.state.embedder,
            reranker=app.state.reranker,
            llm=app.state.llm,
            rewriter=RuleBasedQueryRewriter(),
            top_k=settings.chat_top_k,
            min_evidence_score=settings.chat_min_evidence_score,
            metrics=app.state.metrics,
        )
        try:
            for event, data in events:
                yield format_sse(event, data)
        except ProviderError as exc:
            yield format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_stream(), media_type="text/event-stream", headers=_SSE_HEADERS
    )

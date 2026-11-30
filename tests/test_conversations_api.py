"""S09 conversation + streaming-answer API tests.

Covers the acceptance properties end-to-end through the HTTP API:

* the SSE event sequence is meta → retrieval → delta+ → completed;
* citation numbers in the answer resolve to exactly the retrieval candidates
  shown in the ``retrieval`` event, and persist on the assistant message;
* weak or absent evidence produces an explicit refusal (the LLM is never
  called) that is still streamed and persisted like a normal answer;
* a knowledge base the caller cannot access cannot be chatted with — every
  route answers the same 404 as a missing id;
* messages, citations, and query traces survive the request (reloaded from
  the database through the detail endpoint).
"""

import json
import uuid
from collections.abc import Callable, Sequence

import pytest
from fastapi.testclient import TestClient

from askdocs.chat import REFUSAL_MESSAGE
from askdocs.ingestion import default_handlers
from askdocs.models import JobStatus, KnowledgeBase, MembershipRole, QueryTrace
from askdocs.providers import ChatMessage, LLMProvider, ProviderError
from askdocs.repositories.identity import UserRepository, WorkspaceRepository
from askdocs.worker import process_next_job

MARKDOWN = (
    "# IT Handbook\n\n"
    "## Password policy\n\n"
    "Reset your single sign-on password from the identity portal.\n\n"
    "## Expenses\n\n"
    "Meals are reimbursed up to 60 per day while travelling.\n"
)

SCRIPTED_ANSWER = (
    "Reset it from the identity portal [1]. Meals are capped at 60 per day [2]."
)


class ScriptedLLM(LLMProvider):
    """Answers with a fixed text and records every call it receives."""

    model = "scripted-llm"

    def __init__(self, answer: str = SCRIPTED_ANSWER) -> None:
        self.answer = answer
        self.calls: list[Sequence[ChatMessage]] = []

    def generate(self, messages, *, temperature=0.0, max_tokens=None) -> str:
        self.calls.append(list(messages))
        return self.answer


class ExplodingLLM(LLMProvider):
    """Fails the way a real provider outage does: ProviderError mid-answer."""

    model = "exploding-llm"

    def generate(self, messages, *, temperature=0.0, max_tokens=None) -> str:
        raise ProviderError("upstream chat model unavailable")


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """Decode an SSE body into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        event = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
        assert event is not None and data is not None, f"malformed SSE block: {block!r}"
        events.append((event, data))
    return events


@pytest.fixture
def owner_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("owner@example.com")


@pytest.fixture
def outsider_token(client: TestClient, register_and_login: Callable[..., str]) -> str:
    return register_and_login("outsider@example.com")


@pytest.fixture
def kb_id(client: TestClient, owner_token: str, bearer) -> str:
    headers = bearer(owner_token)
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "eng", "slug": "eng"}, headers=headers
    ).json()
    response = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def scripted_llm(client: TestClient) -> ScriptedLLM:
    llm = ScriptedLLM()
    client.app.state.llm = llm
    return llm


def _ingest_all(client: TestClient) -> None:
    while True:
        with client.app.state.db.session_scope() as session:
            job = process_next_job(
                session,
                handlers=default_handlers(
                    storage=client.app.state.storage,
                    embedding_provider=client.app.state.embedder,
                ),
                worker_id="chat-test",
            )
        if job is None:
            return
        assert job.status == JobStatus.SUCCEEDED, job.result


def _upload_handbook(client: TestClient, kb_id: str, token: str) -> None:
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("handbook.md", MARKDOWN.encode(), "text/markdown")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    _ingest_all(client)


def _create_conversation(
    client: TestClient, kb_id: str, token: str, title: str = ""
) -> dict:
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/conversations",
        json={"title": title},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _ask(client: TestClient, conversation_id: str, token: str, content: str):
    return client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": content},
        headers={"Authorization": f"Bearer {token}"},
    )


# --------------------------------------------------------------------------
# Conversation CRUD + permissions
# --------------------------------------------------------------------------


def test_conversation_routes_require_authentication(
    client: TestClient, kb_id: str, owner_token: str
) -> None:
    conversation = _create_conversation(client, kb_id, owner_token)
    some_id = uuid.uuid4()
    assert client.post(
        f"/api/v1/knowledge-bases/{kb_id}/conversations", json={}
    ).status_code == 401
    assert client.get(f"/api/v1/knowledge-bases/{kb_id}/conversations").status_code == 401
    assert client.get(f"/api/v1/conversations/{conversation['id']}").status_code == 401
    assert client.post(
        f"/api/v1/conversations/{some_id}/messages", json={"content": "hi"}
    ).status_code == 401


def test_create_list_and_get_conversation(
    client: TestClient, kb_id: str, owner_token: str, bearer
) -> None:
    conversation = _create_conversation(client, kb_id, owner_token, title="Passwords")
    assert conversation["title"] == "Passwords"
    assert conversation["knowledge_base_id"] == kb_id

    listing = client.get(
        f"/api/v1/knowledge-bases/{kb_id}/conversations", headers=bearer(owner_token)
    )
    assert listing.status_code == 200
    assert [c["id"] for c in listing.json()] == [conversation["id"]]

    detail = client.get(
        f"/api/v1/conversations/{conversation['id']}", headers=bearer(owner_token)
    )
    assert detail.status_code == 200
    assert detail.json()["messages"] == []


def test_conversation_validates_request_body(
    client: TestClient, kb_id: str, owner_token: str, bearer
) -> None:
    conversation = _create_conversation(client, kb_id, owner_token)
    assert client.post(
        f"/api/v1/knowledge-bases/{kb_id}/conversations",
        json={"title": "x" * 501},
        headers=bearer(owner_token),
    ).status_code == 422
    assert _ask(client, conversation["id"], owner_token, "").status_code == 422
    assert _ask(client, conversation["id"], owner_token, "x" * 4001).status_code == 422


def test_outsider_cannot_create_conversation_in_foreign_kb(
    client: TestClient, kb_id: str, outsider_token: str, bearer
) -> None:
    """越权知识库不可问答: a non-member gets the missing-id 404 on create."""
    existing = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/conversations",
        json={},
        headers=bearer(outsider_token),
    )
    missing = client.post(
        f"/api/v1/knowledge-bases/{uuid.uuid4()}/conversations",
        json={},
        headers=bearer(outsider_token),
    )
    assert existing.status_code == 404
    assert existing.content == missing.content


def test_foreign_conversation_is_404_identical_to_missing(
    client: TestClient, kb_id: str, owner_token: str, outsider_token: str, bearer
) -> None:
    conversation = _create_conversation(client, kb_id, owner_token)
    for method, url, kwargs in [
        ("GET", f"/api/v1/conversations/{conversation['id']}", {}),
        (
            "POST",
            f"/api/v1/conversations/{conversation['id']}/messages",
            {"json": {"content": "leak?"}},
        ),
    ]:
        existing = client.request(method, url, headers=bearer(outsider_token), **kwargs)
        absent = client.request(
            method,
            url.replace(conversation["id"], str(uuid.uuid4())),
            headers=bearer(outsider_token),
            **kwargs,
        )
        assert existing.status_code == 404, f"{method} {url}"
        assert existing.content == absent.content


def test_workspace_member_who_is_not_the_owner_gets_404(
    client: TestClient, kb_id: str, owner_token: str, outsider_token: str, bearer
) -> None:
    """Conversations are private even inside the same workspace."""
    conversation = _create_conversation(client, kb_id, owner_token)
    with client.app.state.db.session_scope() as session:
        knowledge_base = session.get(KnowledgeBase, uuid.UUID(kb_id))
        user = UserRepository(session).get_by_email("outsider@example.com")
        WorkspaceRepository(session).add_member(
            knowledge_base.workspace, user, role=MembershipRole.MEMBER
        )
    response = client.get(
        f"/api/v1/conversations/{conversation['id']}", headers=bearer(outsider_token)
    )
    assert response.status_code == 404


# --------------------------------------------------------------------------
# Streaming answers
# --------------------------------------------------------------------------


def test_message_streams_answer_with_consistent_citations(
    client: TestClient, kb_id: str, owner_token: str, bearer, scripted_llm
) -> None:
    _upload_handbook(client, kb_id, owner_token)
    conversation = _create_conversation(client, kb_id, owner_token)

    response = _ask(client, conversation["id"], owner_token, "password reset and meals")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    # Sequence contract: meta → retrieval → one or more deltas → completed.
    assert names[0] == "meta"
    assert names[1] == "retrieval"
    assert names[-1] == "completed"
    assert set(names[2:-1]) == {"delta"}
    assert len(names) >= 4

    meta = events[0][1]
    assert meta["conversation_id"] == conversation["id"]
    assert meta["query"] == "password reset and meals"

    retrieval = events[1][1]
    candidates = retrieval["candidates"]
    assert len(candidates) >= 2
    assert [c["index"] for c in candidates] == list(range(1, len(candidates) + 1))
    assert retrieval["refused"] is False

    # The streamed deltas reassemble to exactly the completed content.
    streamed = "".join(data["text"] for name, data in events if name == "delta")
    completed = events[-1][1]
    assert streamed == completed["content"] == SCRIPTED_ANSWER
    assert completed["refused"] is False
    assert completed["took_ms"] >= 0

    # Citation numbers resolve against the retrieval event's candidates.
    citations = completed["citations"]
    assert [c["index"] for c in citations] == [1, 2]
    for citation in citations:
        candidate = candidates[citation["index"] - 1]
        assert citation["chunk_id"] == candidate["chunk_id"]
        assert citation["document_id"] == candidate["document_id"]
        assert citation["filename"] == "handbook.md"
    assert citations[0]["heading"] == "Password policy"

    # The prompt the LLM saw numbered evidence the same way.
    prompt = scripted_llm.calls[0][1].content
    assert "[1]" in prompt and "[2]" in prompt

    # Persistence: user + assistant messages with citations, in order.
    detail = client.get(
        f"/api/v1/conversations/{conversation['id']}", headers=bearer(owner_token)
    ).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    user_message, assistant_message = detail["messages"]
    assert user_message["content"] == "password reset and meals"
    assert assistant_message["content"] == SCRIPTED_ANSWER
    assert [c["index"] for c in assistant_message["citations"]] == [1, 2]
    assert assistant_message["id"] == completed["message_id"]
    # The first question titled the conversation.
    assert detail["title"] == "password reset and meals"

    # A query trace links the question, the answer, and the diagnostics.
    with client.app.state.db.session_scope() as session:
        traces = session.query(QueryTrace).all()
    assert len(traces) == 1
    trace = traces[0]
    assert trace.conversation_id == uuid.UUID(conversation["id"])
    assert str(trace.message_id) == completed["message_id"]
    assert trace.model == "scripted-llm"
    assert trace.retrieval["refused"] is False
    assert {"fts", "vector", "rrf", "rerank"} <= set(trace.retrieval["stages"])


def test_weak_evidence_refuses_without_calling_llm(
    client: TestClient, kb_id: str, owner_token: str, bearer, scripted_llm
) -> None:
    _upload_handbook(client, kb_id, owner_token)
    conversation = _create_conversation(client, kb_id, owner_token)

    # No lexical overlap with the handbook: rerank score 0 < threshold.
    response = _ask(client, conversation["id"], owner_token, "quantum banana telescope")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "meta" and names[1] == "retrieval" and names[-1] == "completed"

    assert events[1][1]["refused"] is True
    completed = events[-1][1]
    assert completed["refused"] is True
    assert completed["content"] == REFUSAL_MESSAGE
    assert completed["citations"] == []
    streamed = "".join(data["text"] for name, data in events if name == "delta")
    assert streamed == REFUSAL_MESSAGE
    # The model was never invoked — refusal happens before generation.
    assert scripted_llm.calls == []

    detail = client.get(
        f"/api/v1/conversations/{conversation['id']}", headers=bearer(owner_token)
    ).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["content"] == REFUSAL_MESSAGE
    assert detail["messages"][1]["citations"] == []

    with client.app.state.db.session_scope() as session:
        traces = session.query(QueryTrace).all()
    assert len(traces) == 1
    assert traces[0].retrieval["refused"] is True


def test_empty_knowledge_base_refuses(
    client: TestClient, kb_id: str, owner_token: str, scripted_llm
) -> None:
    conversation = _create_conversation(client, kb_id, owner_token)
    response = _ask(client, conversation["id"], owner_token, "anything at all")
    events = parse_sse(response.text)
    retrieval = events[1][1]
    assert retrieval["candidates"] == []
    assert retrieval["refused"] is True
    assert events[-1][1]["refused"] is True
    assert scripted_llm.calls == []


def test_followup_question_is_rewritten_with_context(
    client: TestClient, kb_id: str, owner_token: str, scripted_llm
) -> None:
    _upload_handbook(client, kb_id, owner_token)
    conversation = _create_conversation(client, kb_id, owner_token)

    first = parse_sse(
        _ask(client, conversation["id"], owner_token, "password reset").text
    )
    assert first[0][1]["rewrite_applied"] is False

    second = parse_sse(
        _ask(client, conversation["id"], owner_token, "and where do I do it?").text
    )
    meta = second[0][1]
    assert meta["rewrite_applied"] is True
    assert meta["rewritten_query"] == "password reset and where do I do it?"
    # The original question is what gets persisted, not the rewrite.
    assert meta["query"] == "and where do I do it?"


def test_provider_failure_streams_error_and_keeps_the_question(
    client: TestClient, kb_id: str, owner_token: str, bearer
) -> None:
    _upload_handbook(client, kb_id, owner_token)
    client.app.state.llm = ExplodingLLM()
    conversation = _create_conversation(client, kb_id, owner_token)

    response = _ask(client, conversation["id"], owner_token, "password reset")
    assert response.status_code == 200  # the stream itself opened fine
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[:2] == ["meta", "retrieval"]
    assert names[-1] == "error"
    assert "unavailable" in events[-1][1]["detail"]

    # The question survived; no half-baked assistant answer was persisted.
    detail = client.get(
        f"/api/v1/conversations/{conversation['id']}", headers=bearer(owner_token)
    ).json()
    assert [m["role"] for m in detail["messages"]] == ["user"]


def test_default_fake_llm_streams_end_to_end(
    client: TestClient, kb_id: str, owner_token: str
) -> None:
    """No scripted LLM: the app's configured fake answers, deterministically."""
    _upload_handbook(client, kb_id, owner_token)
    conversation = _create_conversation(client, kb_id, owner_token)

    first = _ask(client, conversation["id"], owner_token, "password reset")
    second = _ask(client, conversation["id"], owner_token, "password reset")
    first_completed = parse_sse(first.text)[-1][1]
    second_completed = parse_sse(second.text)[-1][1]
    assert first_completed["content"] == second_completed["content"]
    assert first_completed["refused"] is False

"""FastAPI dependencies for authentication and permission enforcement.

Every guard here runs as a FastAPI dependency, which means it resolves
*before* the endpoint body executes — no query or retrieval can happen ahead
of the permission check.

Leak-avoidance convention: if the caller has no membership in the target
workspace (directly or through a knowledge base), the API answers 404 with
the same body as a nonexistent id, so outsiders cannot probe which
workspaces or knowledge bases exist. A caller who *is* a member but lacks
the required role gets 403 — they can already see the resource, so refusing
the action reveals nothing new.
"""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from askdocs.models import (
    Conversation,
    KnowledgeBase,
    Membership,
    MembershipRole,
    User,
    Workspace,
)
from askdocs.repositories.chat import ConversationRepository
from askdocs.repositories.identity import UserRepository, WorkspaceRepository
from askdocs.repositories.knowledge import KnowledgeBaseRepository
from askdocs.security import TokenError, decode_access_token

_ROLE_RANK = {
    MembershipRole.MEMBER: 1,
    MembershipRole.ADMIN: 2,
    MembershipRole.OWNER: 3,
}

_NOT_FOUND = HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)

bearer_scheme = HTTPBearer(auto_error=False)


def get_session(request: Request) -> Iterator[Session]:
    """One session per request; commits on success, rolls back on error."""
    with request.app.state.db.session_scope() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


def get_current_user(
    request: Request,
    session: SessionDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _UNAUTHORIZED
    settings = request.app.state.settings
    try:
        payload = decode_access_token(
            credentials.credentials,
            secret_key=settings.secret_key,
            algorithm=settings.jwt_algorithm,
        )
    except TokenError:
        raise _UNAUTHORIZED from None
    user = UserRepository(session).get(payload.user_id)
    if user is None or not user.is_active:
        raise _UNAUTHORIZED
    return user


CurrentUserDep = Annotated[User, Depends(get_current_user)]


@dataclass(frozen=True)
class WorkspaceContext:
    """The resolved workspace plus the caller's membership in it."""

    workspace: Workspace
    membership: Membership
    user: User

    @property
    def role(self) -> MembershipRole:
        return self.membership.role


@dataclass(frozen=True)
class KnowledgeBaseContext:
    """The resolved knowledge base plus the caller's membership in its workspace."""

    knowledge_base: KnowledgeBase
    membership: Membership
    user: User

    @property
    def role(self) -> MembershipRole:
        return self.membership.role


def _check_role(role: MembershipRole, minimum: MembershipRole) -> None:
    if _ROLE_RANK[role] < _ROLE_RANK[minimum]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions"
        )


def require_workspace_role(minimum: MembershipRole = MembershipRole.MEMBER):
    """Dependency factory: caller must be a member of ``{workspace_id}`` with at
    least ``minimum`` role. Non-members get the same 404 as a missing id."""

    def dependency(
        workspace_id: uuid.UUID,
        session: SessionDep,
        user: CurrentUserDep,
    ) -> WorkspaceContext:
        repo = WorkspaceRepository(session)
        workspace = repo.get(workspace_id)
        if workspace is None:
            raise _NOT_FOUND
        membership = repo.get_membership(user_id=user.id, workspace_id=workspace.id)
        if membership is None:
            raise _NOT_FOUND
        _check_role(membership.role, minimum)
        return WorkspaceContext(workspace=workspace, membership=membership, user=user)

    return dependency


def require_knowledge_base_role(minimum: MembershipRole = MembershipRole.MEMBER):
    """Dependency factory: caller must have at least ``minimum`` role in the
    workspace owning ``{knowledge_base_id}``. The check runs before the
    endpoint touches the knowledge base's contents."""

    def dependency(
        knowledge_base_id: uuid.UUID,
        session: SessionDep,
        user: CurrentUserDep,
    ) -> KnowledgeBaseContext:
        knowledge_base = KnowledgeBaseRepository(session).get(knowledge_base_id)
        if knowledge_base is None:
            raise _NOT_FOUND
        membership = WorkspaceRepository(session).get_membership(
            user_id=user.id, workspace_id=knowledge_base.workspace_id
        )
        if membership is None:
            raise _NOT_FOUND
        _check_role(membership.role, minimum)
        return KnowledgeBaseContext(
            knowledge_base=knowledge_base, membership=membership, user=user
        )

    return dependency


@dataclass(frozen=True)
class ConversationContext:
    """The caller's own conversation plus the knowledge base it queries."""

    conversation: Conversation
    knowledge_base: KnowledgeBase
    user: User


def require_conversation_owner():
    """Dependency: ``{conversation_id}`` must belong to the caller, and the
    caller must still be a member of the workspace owning its knowledge base
    (membership may have been revoked since the conversation was created).

    Strangers, non-owners, and revoked members all get the same 404 as a
    missing id — a conversation's existence is never revealed."""

    def dependency(
        conversation_id: uuid.UUID,
        session: SessionDep,
        user: CurrentUserDep,
    ) -> ConversationContext:
        conversation = ConversationRepository(session).get(conversation_id)
        if conversation is None or conversation.user_id != user.id:
            raise _NOT_FOUND
        knowledge_base = KnowledgeBaseRepository(session).get(
            conversation.knowledge_base_id
        )
        if knowledge_base is None:
            raise _NOT_FOUND
        membership = WorkspaceRepository(session).get_membership(
            user_id=user.id, workspace_id=knowledge_base.workspace_id
        )
        if membership is None:
            raise _NOT_FOUND
        return ConversationContext(
            conversation=conversation, knowledge_base=knowledge_base, user=user
        )

    return dependency

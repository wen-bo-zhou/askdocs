"""Knowledge-base endpoints, gated by workspace membership and role.

Reads require membership in the owning workspace; creation additionally
requires the admin role. Both guards are FastAPI dependencies
(``require_workspace_role`` / ``require_knowledge_base_role``), so the
permission decision is made before any knowledge-base data is queried.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError

from askdocs.api.deps import (
    KnowledgeBaseContext,
    SessionDep,
    WorkspaceContext,
    require_knowledge_base_role,
    require_workspace_role,
)
from askdocs.api.schemas import KnowledgeBaseCreateRequest, KnowledgeBaseResponse
from askdocs.models import MembershipRole
from askdocs.repositories.knowledge import KnowledgeBaseRepository

router = APIRouter(tags=["knowledge-bases"])

MemberWorkspaceDep = Annotated[WorkspaceContext, Depends(require_workspace_role())]
AdminWorkspaceDep = Annotated[
    WorkspaceContext, Depends(require_workspace_role(MembershipRole.ADMIN))
]
MemberKnowledgeBaseDep = Annotated[KnowledgeBaseContext, Depends(require_knowledge_base_role())]


@router.get(
    "/workspaces/{workspace_id}/knowledge-bases", response_model=list[KnowledgeBaseResponse]
)
def list_knowledge_bases(
    context: MemberWorkspaceDep, session: SessionDep
) -> list[KnowledgeBaseResponse]:
    knowledge_bases = KnowledgeBaseRepository(session).list_for_workspace(context.workspace.id)
    return [KnowledgeBaseResponse.model_validate(kb) for kb in knowledge_bases]


@router.post(
    "/workspaces/{workspace_id}/knowledge-bases",
    status_code=status.HTTP_201_CREATED,
    response_model=KnowledgeBaseResponse,
)
def create_knowledge_base(
    body: KnowledgeBaseCreateRequest, context: AdminWorkspaceDep, session: SessionDep
) -> KnowledgeBaseResponse:
    repo = KnowledgeBaseRepository(session)
    if repo.get_by_name(workspace_id=context.workspace.id, name=body.name) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge base with this name already exists",
        )
    try:
        knowledge_base = repo.create(
            workspace=context.workspace, name=body.name, description=body.description
        )
    except IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge base with this name already exists",
        ) from None
    return KnowledgeBaseResponse.model_validate(knowledge_base)


@router.get("/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseResponse)
def read_knowledge_base(context: MemberKnowledgeBaseDep) -> KnowledgeBaseResponse:
    return KnowledgeBaseResponse.model_validate(context.knowledge_base)

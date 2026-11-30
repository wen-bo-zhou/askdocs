"""Workspace endpoints: creation, listing, and membership-gated reads."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError

from askdocs.api.deps import CurrentUserDep, SessionDep, WorkspaceContext, require_workspace_role
from askdocs.api.schemas import WorkspaceCreateRequest, WorkspaceResponse
from askdocs.repositories.identity import WorkspaceRepository

router = APIRouter(prefix="/workspaces", tags=["workspaces"])

MemberWorkspaceDep = Annotated[WorkspaceContext, Depends(require_workspace_role())]


@router.post("", status_code=status.HTTP_201_CREATED, response_model=WorkspaceResponse)
def create_workspace(
    body: WorkspaceCreateRequest, session: SessionDep, current_user: CurrentUserDep
) -> WorkspaceResponse:
    workspaces = WorkspaceRepository(session)
    if workspaces.get_by_slug(body.slug) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Slug already taken")
    try:
        # The pre-check above gives a clean 409; the DB unique constraint is
        # the authoritative guard against a concurrent create racing past it.
        workspace = workspaces.create(name=body.name, slug=body.slug, owner=current_user)
    except IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Slug already taken"
        ) from None
    return WorkspaceResponse.model_validate(workspace)


@router.get("", response_model=list[WorkspaceResponse])
def list_my_workspaces(
    session: SessionDep, current_user: CurrentUserDep
) -> list[WorkspaceResponse]:
    workspaces = WorkspaceRepository(session).list_for_user(current_user.id)
    return [WorkspaceResponse.model_validate(workspace) for workspace in workspaces]


@router.get("/{workspace_id}", response_model=WorkspaceResponse)
def read_workspace(context: MemberWorkspaceDep) -> WorkspaceResponse:
    return WorkspaceResponse.model_validate(context.workspace)

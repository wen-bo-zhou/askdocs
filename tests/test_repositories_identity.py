"""Repository tests: users, workspaces, memberships.

Covers CRUD, unique constraints, foreign-key enforcement, and both ORM-level
and database-level cascade deletes.
"""

import uuid

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from askdocs.models import KnowledgeBase, Membership, MembershipRole, Workspace
from askdocs.repositories import UserRepository, WorkspaceRepository


@pytest.fixture
def users(session: Session) -> UserRepository:
    return UserRepository(session)


@pytest.fixture
def workspaces(session: Session) -> WorkspaceRepository:
    return WorkspaceRepository(session)


def test_user_crud(session: Session, users: UserRepository) -> None:
    user = users.create(email="ada@example.com", display_name="Ada", password_hash="h")
    assert users.get(user.id) is not None
    assert users.get_by_email("ada@example.com").id == user.id  # type: ignore[union-attr]

    user.display_name = "Ada Lovelace"
    session.flush()
    assert users.get(user.id).display_name == "Ada Lovelace"  # type: ignore[union-attr]

    users.delete(user)
    assert users.get(user.id) is None
    assert users.list_all() == []


def test_duplicate_email_rejected(session: Session, users: UserRepository) -> None:
    users.create(email="ada@example.com", display_name="Ada", password_hash="h")
    with pytest.raises(IntegrityError):
        users.create(email="ada@example.com", display_name="Ada2", password_hash="h")


def test_workspace_created_with_owner_membership(
    session: Session, users: UserRepository, workspaces: WorkspaceRepository
) -> None:
    owner = users.create(email="owner@example.com", display_name="Owner", password_hash="h")
    workspace = workspaces.create(name="Engineering", slug="eng", owner=owner)

    membership = workspaces.get_membership(user_id=owner.id, workspace_id=workspace.id)
    assert membership is not None
    assert membership.role == MembershipRole.OWNER
    assert workspaces.get_by_slug("eng").id == workspace.id  # type: ignore[union-attr]
    assert [w.id for w in workspaces.list_for_user(owner.id)] == [workspace.id]


def test_duplicate_slug_rejected(workspaces: WorkspaceRepository) -> None:
    workspaces.create(name="One", slug="same")
    with pytest.raises(IntegrityError):
        workspaces.create(name="Two", slug="same")


def test_duplicate_membership_rejected(
    session: Session, users: UserRepository, workspaces: WorkspaceRepository
) -> None:
    user = users.create(email="m@example.com", display_name="M", password_hash="h")
    workspace = workspaces.create(name="W", slug="w")
    workspaces.add_member(workspace, user)
    with pytest.raises(IntegrityError):
        workspaces.add_member(workspace, user, role=MembershipRole.ADMIN)


def test_membership_requires_existing_user_and_workspace(
    session: Session, workspaces: WorkspaceRepository
) -> None:
    workspace = workspaces.create(name="W", slug="w")
    session.add(Membership(user_id=uuid.uuid4(), workspace_id=workspace.id))
    with pytest.raises(IntegrityError):
        session.flush()


def test_delete_workspace_cascades_memberships_and_knowledge_bases(
    session: Session, users: UserRepository, workspaces: WorkspaceRepository
) -> None:
    user = users.create(email="u@example.com", display_name="U", password_hash="h")
    workspace = workspaces.create(name="W", slug="w", owner=user)
    session.add(KnowledgeBase(workspace_id=workspace.id, name="KB"))
    session.flush()

    workspaces.delete(workspace)

    assert session.scalar(select(func.count()).select_from(Membership)) == 0
    assert session.scalar(select(func.count()).select_from(KnowledgeBase)) == 0


def test_delete_user_cascades_memberships(
    session: Session, users: UserRepository, workspaces: WorkspaceRepository
) -> None:
    user = users.create(email="u@example.com", display_name="U", password_hash="h")
    workspaces.create(name="W", slug="w", owner=user)

    users.delete(user)

    assert session.scalar(select(func.count()).select_from(Membership)) == 0
    assert session.scalar(select(func.count()).select_from(Workspace)) == 1


def test_database_level_cascade_on_bulk_delete(
    session: Session, users: UserRepository, workspaces: WorkspaceRepository
) -> None:
    """A bulk SQL DELETE bypasses ORM cascades; the FK ondelete rules must hold."""
    user = users.create(email="u@example.com", display_name="U", password_hash="h")
    workspace = workspaces.create(name="W", slug="w", owner=user)
    session.add(KnowledgeBase(workspace_id=workspace.id, name="KB"))
    session.flush()

    session.execute(delete(Workspace).where(Workspace.id == workspace.id))
    session.expire_all()

    assert session.scalar(select(func.count()).select_from(Membership)) == 0
    assert session.scalar(select(func.count()).select_from(KnowledgeBase)) == 0

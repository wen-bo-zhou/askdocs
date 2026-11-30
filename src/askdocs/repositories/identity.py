"""Repositories for users, workspaces, and memberships."""

import uuid

from sqlalchemy import select

from askdocs.models import Membership, MembershipRole, User, Workspace
from askdocs.repositories.base import Repository


class UserRepository(Repository[User]):
    model = User

    def create(self, *, email: str, display_name: str, password_hash: str) -> User:
        return self.add(
            User(email=email, display_name=display_name, password_hash=password_hash)
        )

    def get_by_email(self, email: str) -> User | None:
        return self.session.scalar(select(User).where(User.email == email))


class WorkspaceRepository(Repository[Workspace]):
    model = Workspace

    def create(
        self, *, name: str, slug: str, owner: User | None = None
    ) -> Workspace:
        workspace = Workspace(name=name, slug=slug)
        if owner is not None:
            workspace.memberships.append(Membership(user_id=owner.id, role=MembershipRole.OWNER))
        return self.add(workspace)

    def get_by_slug(self, slug: str) -> Workspace | None:
        return self.session.scalar(select(Workspace).where(Workspace.slug == slug))

    def add_member(
        self,
        workspace: Workspace,
        user: User,
        *,
        role: MembershipRole = MembershipRole.MEMBER,
    ) -> Membership:
        membership = Membership(workspace_id=workspace.id, user_id=user.id, role=role)
        self.session.add(membership)
        self.session.flush()
        return membership

    def get_membership(self, *, user_id: uuid.UUID, workspace_id: uuid.UUID) -> Membership | None:
        stmt = select(Membership).where(
            Membership.user_id == user_id, Membership.workspace_id == workspace_id
        )
        return self.session.scalar(stmt)

    def list_members(self, workspace_id: uuid.UUID) -> list[Membership]:
        stmt = select(Membership).where(Membership.workspace_id == workspace_id)
        return list(self.session.scalars(stmt))

    def list_for_user(self, user_id: uuid.UUID) -> list[Workspace]:
        stmt = (
            select(Workspace)
            .join(Membership, Membership.workspace_id == Workspace.id)
            .where(Membership.user_id == user_id)
            .order_by(Workspace.created_at)
        )
        return list(self.session.scalars(stmt))

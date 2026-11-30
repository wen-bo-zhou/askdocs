"""Tests for engine/session management in askdocs.db."""

import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from askdocs.db import Database
from askdocs.models import Membership, User


def _user(email: str = "a@example.com") -> User:
    return User(email=email, display_name="A", password_hash="hash")


def test_session_scope_commits_on_success(db: Database) -> None:
    with db.session_scope() as session:
        session.add(_user())
    with db.session_scope() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 1


def test_session_scope_rolls_back_on_error(db: Database) -> None:
    with pytest.raises(RuntimeError, match="boom"), db.session_scope() as session:
        session.add(_user())
        session.flush()
        raise RuntimeError("boom")
    with db.session_scope() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 0


def test_sqlite_foreign_keys_are_enforced(db: Database) -> None:
    with pytest.raises(IntegrityError), db.session_scope() as session:
        session.add(Membership(user_id=uuid.uuid4(), workspace_id=uuid.uuid4()))
        session.flush()


def test_create_all_is_idempotent(db: Database) -> None:
    db.create_all()
    db.create_all()


def test_check_passes_against_live_database(db: Database) -> None:
    db.check()


def test_check_raises_for_unreachable_database(tmp_path) -> None:
    bad = Database(f"sqlite:///{tmp_path}/missing-dir/nope.db")
    with pytest.raises(Exception):  # noqa: B017 - any driver error means "not ready"
        bad.check()
    bad.dispose()

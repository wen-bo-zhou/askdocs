"""Shared fixtures: an isolated in-memory database per test."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from askdocs.config import Settings
from askdocs.db import Database
from askdocs.main import create_app

TEST_SECRET_KEY = "test-secret-key-for-hmac-signing-32b"


@pytest.fixture
def db() -> Iterator[Database]:
    database = Database("sqlite://")
    database.create_all()
    yield database
    database.dispose()


@pytest.fixture
def session(db: Database) -> Iterator[Session]:
    session = db.session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture
def client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        environment="test",
        database_url="sqlite://",
        secret_key=TEST_SECRET_KEY,
        storage_dir=str(tmp_path / "storage"),
    )
    app = create_app(settings)
    app.state.db.create_all()
    with TestClient(app) as test_client:
        yield test_client


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def make_client(tmp_path) -> Iterator[Callable[..., TestClient]]:
    """Factory for extra TestClients with Settings overrides.

    Each client gets its own app, in-memory database, and storage dir, so
    tests can vary configuration (rate limits, quotas) without interfering
    with the shared ``client`` fixture.
    """
    stack = ExitStack()
    counter = 0

    def _make(**overrides) -> TestClient:
        nonlocal counter
        counter += 1
        params = {
            "environment": "test",
            "database_url": "sqlite://",
            "secret_key": TEST_SECRET_KEY,
            "storage_dir": str(tmp_path / f"storage-{counter}"),
        }
        params.update(overrides)
        settings = Settings(**params)
        app = create_app(settings)
        app.state.db.create_all()
        return stack.enter_context(TestClient(app))

    yield _make
    stack.close()


@pytest.fixture
def bearer() -> Callable[[str], dict[str, str]]:
    """Build an Authorization header dict from a bearer token."""
    return auth_headers


@pytest.fixture
def register_and_login(client: TestClient) -> Callable[..., str]:
    """Register a user through the API and return a bearer token for them."""

    def _register_and_login(
        email: str, *, password: str = "correct-horse-battery", display_name: str = "Test User"
    ) -> str:
        response = client.post(
            "/api/v1/auth/register",
            json={"email": email, "display_name": display_name, "password": password},
        )
        assert response.status_code == 201, response.text
        response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        assert response.status_code == 200, response.text
        return response.json()["access_token"]

    return _register_and_login

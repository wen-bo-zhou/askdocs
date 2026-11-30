"""API tests for registration, login, and the current-user dependency."""

import uuid
from collections.abc import Callable

from fastapi.testclient import TestClient


def test_register_returns_created_user_without_password(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice",
            "password": "correct-horse-battery",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "alice@example.com"
    assert body["display_name"] == "Alice"
    assert body["is_active"] is True
    assert "password" not in body
    assert "password_hash" not in body


def test_register_duplicate_email_conflicts(client: TestClient) -> None:
    payload = {"email": "alice@example.com", "display_name": "Alice", "password": "pw-12345678"}
    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    assert client.post("/api/v1/auth/register", json=payload).status_code == 409


def test_register_rejects_short_password(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "display_name": "Alice", "password": "short"},
    )
    assert response.status_code == 422


def test_register_rejects_invalid_email(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "not-an-email", "display_name": "Alice", "password": "pw-12345678"},
    )
    assert response.status_code == 422


def test_login_returns_usable_token(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
) -> None:
    token = register_and_login("alice@example.com")
    response = client.get("/api/v1/auth/me", headers=bearer(token))
    assert response.status_code == 200
    assert response.json()["email"] == "alice@example.com"


def test_login_response_shape(client: TestClient) -> None:
    client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "display_name": "Alice", "password": "pw-12345678"},
    )
    response = client.post(
        "/api/v1/auth/login", json={"email": "alice@example.com", "password": "pw-12345678"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 3600
    assert body["access_token"]


def test_login_wrong_password_and_unknown_email_get_identical_error(client: TestClient) -> None:
    client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "display_name": "Alice", "password": "pw-12345678"},
    )
    wrong_password = client.post(
        "/api/v1/auth/login", json={"email": "alice@example.com", "password": "wrong-password"}
    )
    unknown_email = client.post(
        "/api/v1/auth/login", json={"email": "nobody@example.com", "password": "pw-12345678"}
    )
    assert wrong_password.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json()


def test_me_requires_authentication(client: TestClient) -> None:
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_me_rejects_garbage_token(
    client: TestClient, bearer: Callable[[str], dict[str, str]]
) -> None:
    response = client.get("/api/v1/auth/me", headers=bearer("garbage-token"))
    assert response.status_code == 401


def test_me_rejects_token_signed_with_other_key(
    client: TestClient, bearer: Callable[[str], dict[str, str]]
) -> None:
    from askdocs.security import create_access_token

    foreign = create_access_token(
        user_id=uuid.uuid4(), secret_key="attacker-controlled-key-32-bytes!"
    )
    assert client.get("/api/v1/auth/me", headers=bearer(foreign)).status_code == 401


def test_deactivated_user_loses_access(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
) -> None:
    token = register_and_login("alice@example.com")
    with client.app.state.db.session_scope() as session:  # type: ignore[attr-defined]
        from askdocs.repositories.identity import UserRepository

        user = UserRepository(session).get_by_email("alice@example.com")
        assert user is not None
        user.is_active = False

    # Existing tokens stop working...
    assert client.get("/api/v1/auth/me", headers=bearer(token)).status_code == 401
    # ...and new logins are refused with the same generic 401.
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "correct-horse-battery"},
    )
    assert response.status_code == 401


def test_token_for_deleted_user_rejected(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
) -> None:
    token = register_and_login("alice@example.com")
    with client.app.state.db.session_scope() as session:  # type: ignore[attr-defined]
        from askdocs.repositories.identity import UserRepository

        user = UserRepository(session).get_by_email("alice@example.com")
        assert user is not None
        session.delete(user)

    assert client.get("/api/v1/auth/me", headers=bearer(token)).status_code == 401

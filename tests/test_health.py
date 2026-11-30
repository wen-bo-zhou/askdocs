"""Tests for the health endpoints and app factory."""

from fastapi.testclient import TestClient

from askdocs.config import Settings
from askdocs.main import create_app


def make_client(**overrides: object) -> TestClient:
    overrides.setdefault("database_url", "sqlite://")
    settings = Settings(environment="test", **overrides)  # type: ignore[arg-type]
    return TestClient(create_app(settings))


def test_healthz_returns_ok() -> None:
    client = make_client()
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_returns_ok_with_config_check() -> None:
    client = make_client()
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["checks"]["config"] == "ok"
    assert body["checks"]["database"] == "ok"


def test_app_metadata_from_settings() -> None:
    client = make_client(app_name="AskDocs Test", version="9.9.9")
    response = client.get("/openapi.json")
    assert response.status_code == 200
    info = response.json()["info"]
    assert info["title"] == "AskDocs Test"
    assert info["version"] == "9.9.9"


def test_cors_middleware_applied_when_origins_configured() -> None:
    client = make_client(cors_origins="https://app.example.com")
    response = client.options(
        "/healthz",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"

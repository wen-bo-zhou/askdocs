"""Tests for settings loading and validation."""

import pytest
from pydantic import ValidationError

from askdocs.config import Settings


def test_defaults_are_local_dev_friendly() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "AskDocs"
    assert settings.environment == "local"
    assert settings.database_url.startswith("sqlite")
    assert settings.log_level == "INFO"
    assert settings.cors_origin_list == []


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASKDOCS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("ASKDOCS_DATABASE_URL", "postgresql://db/askdocs")
    settings = Settings(_env_file=None)
    assert settings.log_level == "DEBUG"
    assert settings.database_url == "postgresql://db/askdocs"


def test_invalid_environment_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(environment="not-a-real-env", _env_file=None)


def test_cors_origin_list_parsing() -> None:
    settings = Settings(cors_origins=" https://a.com ,https://b.com, ", _env_file=None)
    assert settings.cors_origin_list == ["https://a.com", "https://b.com"]


def test_production_rejects_default_secret_key() -> None:
    with pytest.raises(ValidationError, match="ASKDOCS_SECRET_KEY"):
        Settings(environment="production", _env_file=None)


def test_production_rejects_short_secret_key() -> None:
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(environment="production", secret_key="too-short", _env_file=None)


def test_production_accepts_real_secret_key() -> None:
    settings = Settings(
        environment="production",
        secret_key="a-genuinely-long-random-production-secret",
        _env_file=None,
    )
    assert settings.environment == "production"

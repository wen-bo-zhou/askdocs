"""S11 security-hardening tests: log redaction and the audit trail.

Covers the acceptance properties:

* secrets never reach the log stream: extras whose keys name a credential
  are replaced with ``***``, bearer tokens inside free text are masked, and
  a full register→login flow emits no record containing the password;
* security-relevant actions (register, login success/failure, document
  upload/delete/retry) emit structured audit events with stable actions,
  outcomes, and actor/document identifiers — and never the credentials.
"""

import io
import logging
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from askdocs.logging import JsonFormatter, RequestContextFilter, SensitiveDataFilter

PASSWORD = "super-secret-password-1"


def _record(msg: str = "message", **extras) -> logging.LogRecord:
    record = logging.LogRecord("askdocs.test", logging.INFO, __file__, 1, msg, (), None)
    for key, value in extras.items():
        setattr(record, key, value)
    return record


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    """Capture the real logging pipeline (JSON formatter + both filters)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(SensitiveDataFilter())
    handler.addFilter(RequestContextFilter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield stream
    finally:
        root.removeHandler(handler)


# --- redaction ---------------------------------------------------------------


def test_sensitive_extra_keys_are_redacted() -> None:
    record = _record(
        password="hunter2",
        hashed_password="pbkdf2$...",
        authorization="Bearer abc.def.ghi",
        access_token="tok",
        api_key="k",
        user_id="u-1",
    )
    SensitiveDataFilter().filter(record)
    assert record.password == "***"  # type: ignore[attr-defined]
    assert record.hashed_password == "***"  # type: ignore[attr-defined]
    assert record.authorization == "***"  # type: ignore[attr-defined]
    assert record.access_token == "***"  # type: ignore[attr-defined]
    assert record.api_key == "***"  # type: ignore[attr-defined]
    assert record.user_id == "u-1"  # type: ignore[attr-defined]


def test_nested_structures_are_redacted_recursively() -> None:
    record = _record(details={"credentials": {"secret": "s3cr3t"}, "count": 2})
    SensitiveDataFilter().filter(record)
    assert record.details == {"credentials": "***", "count": 2}  # type: ignore[attr-defined]


def test_bearer_tokens_in_free_text_are_masked() -> None:
    record = _record("upstream rejected Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig loudly")
    SensitiveDataFilter().filter(record)
    assert "eyJhbGciOiJIUzI1NiJ9" not in record.getMessage()
    assert "Bearer ***" in record.getMessage()


def test_login_flow_never_logs_the_password(
    client: TestClient, log_stream: io.StringIO
) -> None:
    register = client.post(
        "/api/v1/auth/register",
        json={"email": "redact@example.com", "display_name": "R", "password": PASSWORD},
    )
    assert register.status_code == 201, register.text
    login = client.post(
        "/api/v1/auth/login", json={"email": "redact@example.com", "password": PASSWORD}
    )
    assert login.status_code == 200, login.text
    access_token = login.json()["access_token"]

    output = log_stream.getvalue()
    assert output, "the pipeline must have captured log records"
    assert PASSWORD not in output
    assert access_token not in output
    # The audit events did fire — redaction did not silence the trail.
    assert "auth.login" in output


# --- audit trail --------------------------------------------------------------


def _audit_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if getattr(record, "event_type", None) == "audit"
    ]


def test_login_success_and_failure_emit_audit_events(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    client.post(
        "/api/v1/auth/register",
        json={"email": "audit@example.com", "display_name": "A", "password": PASSWORD},
    )
    with caplog.at_level(logging.INFO, logger="askdocs.audit"):
        client.post("/api/v1/auth/login", json={"email": "audit@example.com", "password": PASSWORD})
        client.post(
            "/api/v1/auth/login", json={"email": "audit@example.com", "password": "wrong-pass-999"}
        )

    events = _audit_events(caplog)
    by_outcome = {(r.action, r.outcome) for r in events}  # type: ignore[attr-defined]
    assert ("auth.register", "success") in by_outcome
    assert ("auth.login", "success") in by_outcome
    assert ("auth.login", "failure") in by_outcome

    failure = next(r for r in events if r.outcome == "failure")  # type: ignore[attr-defined]
    assert failure.reason == "invalid_credentials"  # type: ignore[attr-defined]
    assert failure.email == "audit@example.com"  # type: ignore[attr-defined]

    success = next(
        r for r in events if r.action == "auth.login" and r.outcome == "success"  # type: ignore[attr-defined]
    )
    assert success.actor_id  # type: ignore[attr-defined]

    # No audit record leaks the password, whichever field it might hide in.
    for record in events:
        for value in record.__dict__.values():
            assert PASSWORD not in str(value)


def test_document_lifecycle_emits_audit_events(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    token = register_and_login("doc-audit@example.com")
    headers = bearer(token)
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "eng", "slug": "eng"}, headers=headers
    ).json()
    kb = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    ).json()

    with caplog.at_level(logging.INFO, logger="askdocs.audit"):
        upload = client.post(
            f"/api/v1/knowledge-bases/{kb['id']}/documents",
            files={"file": ("handbook.md", b"# H\n\nsome content", "text/markdown")},
            headers=headers,
        )
        assert upload.status_code == 201, upload.text
        document_id = upload.json()["id"]
        delete = client.delete(
            f"/api/v1/knowledge-bases/{kb['id']}/documents/{document_id}", headers=headers
        )
        assert delete.status_code == 204, delete.text

    events = _audit_events(caplog)
    actions = [r.action for r in events]  # type: ignore[attr-defined]
    assert "document.upload" in actions
    assert "document.delete" in actions

    upload_event = next(r for r in events if r.action == "document.upload")  # type: ignore[attr-defined]
    assert upload_event.document_id == document_id  # type: ignore[attr-defined]
    assert upload_event.actor_id  # type: ignore[attr-defined]
    assert upload_event.deduplicated is False  # type: ignore[attr-defined]

    delete_event = next(r for r in events if r.action == "document.delete")  # type: ignore[attr-defined]
    assert delete_event.document_id == document_id  # type: ignore[attr-defined]


def test_audit_records_carry_the_request_id(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.handler.addFilter(RequestContextFilter())
    with caplog.at_level(logging.INFO, logger="askdocs.audit"):
        response = client.post(
            "/api/v1/auth/register",
            json={"email": "join@example.com", "display_name": "J", "password": PASSWORD},
        )
    assert response.status_code == 201, response.text
    events = _audit_events(caplog)
    assert events
    assert getattr(events[0], "request_id", None) == response.headers["x-request-id"]

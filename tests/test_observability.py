"""S11 observability tests: request ids, metrics, rate limits, security headers.

Covers the acceptance properties:

* every response carries ``X-Request-ID``/``X-Trace-ID``; client-supplied
  ids are propagated when safe and replaced when not;
* the request id is stamped on log records emitted inside the request, and
  the trace id rides the ingest job payload into the worker, so one trace
  joins the upload request and the job it caused;
* ``/metrics`` exposes request counts, latency histograms, retrieval
  latency, LLM token usage, and job failures in Prometheus text format;
* the fixed-window rate limiter returns 429 + Retry-After, is stricter on
  the auth endpoints, and never throttles probes or the metrics scrape;
* every response carries the security headers (HSTS only in production);
* the per-knowledge-base document quota rejects growth but not dedup hits.
"""

import logging
import uuid
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

import askdocs.observability as observability
from askdocs.ingestion import INGEST_JOB_TYPE, default_handlers, ingest_idempotency_key
from askdocs.logging import RequestContextFilter
from askdocs.models import JobStatus
from askdocs.observability import MetricsRegistry, RateLimiter, route_label
from askdocs.repositories.jobs import JobRepository
from askdocs.worker import process_next_job

MARKDOWN = (
    "# IT Handbook\n\n"
    "## Password policy\n\n"
    "Reset your single sign-on password from the identity portal.\n"
)


# --- request / trace ids ----------------------------------------------------


def test_every_response_carries_request_and_trace_ids(client: TestClient) -> None:
    response = client.get("/healthz")
    request_id = response.headers["x-request-id"]
    assert request_id
    # No incoming trace id: the trace starts at this request.
    assert response.headers["x-trace-id"] == request_id


def test_incoming_request_and_trace_ids_are_propagated(client: TestClient) -> None:
    response = client.get(
        "/healthz", headers={"X-Request-ID": "req-abc-123", "X-Trace-ID": "trace-xyz-9"}
    )
    assert response.headers["x-request-id"] == "req-abc-123"
    assert response.headers["x-trace-id"] == "trace-xyz-9"


def test_unsafe_incoming_request_id_is_replaced(client: TestClient) -> None:
    # Header values are echoed into logs; anything outside the safe alphabet
    # must be swapped for a server-generated id, never reflected.
    response = client.get("/healthz", headers={"X-Request-ID": "bad id (with) spaces"})
    assert response.headers["x-request-id"] != "bad id (with) spaces"
    assert len(response.headers["x-request-id"]) == 32  # uuid4 hex


def test_request_id_is_stamped_on_log_records(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.handler.addFilter(RequestContextFilter())
    with caplog.at_level(logging.INFO):
        response = client.get("/healthz")
    request_id = response.headers["x-request-id"]
    completed = [
        record
        for record in caplog.records
        if record.name == "askdocs.observability"
        and record.getMessage() == "request completed"
        and getattr(record, "request_id", None) == request_id
    ]
    assert completed, "the access log line must carry the response's request id"
    assert completed[0].status == 200
    assert completed[0].trace_id == request_id


def test_trace_id_flows_from_upload_request_into_worker(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    token = register_and_login("trace@example.com")
    headers = bearer(token)
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "eng", "slug": "eng"}, headers=headers
    ).json()
    kb = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    ).json()
    upload = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/documents",
        files={"file": ("handbook.md", MARKDOWN.encode(), "text/markdown")},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    trace_id = upload.headers["x-trace-id"]
    document_id = upload.json()["id"]

    with client.app.state.db.session_scope() as session:
        stored = JobRepository(session).get_by_idempotency_key(
            ingest_idempotency_key(uuid.UUID(document_id))
        )
    assert stored is not None, "upload must enqueue its ingest job"
    assert stored.payload["trace_id"] == trace_id

    def spy_handler(session, job) -> dict:
        logging.getLogger("askdocs.tests.spy").info("handling job")
        return {"ok": True}

    caplog.handler.addFilter(RequestContextFilter())
    with (
        caplog.at_level(logging.INFO, logger="askdocs.tests.spy"),
        client.app.state.db.session_scope() as session,
    ):
        processed = process_next_job(
            session, handlers={INGEST_JOB_TYPE: spy_handler}, worker_id="trace-worker"
        )
    assert processed is not None and processed.status == JobStatus.SUCCEEDED
    spy_records = [r for r in caplog.records if r.name == "askdocs.tests.spy"]
    assert spy_records, "the handler's log line must be captured"
    assert getattr(spy_records[0], "trace_id", None) == trace_id


# --- metrics -----------------------------------------------------------------


def test_metrics_endpoint_exposes_http_request_metrics(client: TestClient) -> None:
    client.get("/healthz")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "# TYPE askdocs_http_requests_total counter" in body
    assert 'askdocs_http_requests_total{method="GET",route="/healthz",status="200"}' in body
    assert "# TYPE askdocs_http_request_duration_seconds histogram" in body
    assert 'askdocs_http_request_duration_seconds_count{method="GET",route="/healthz"}' in body


def test_metrics_route_labels_collapse_uuid_segments(client: TestClient) -> None:
    missing_id = uuid.uuid4()
    client.get(f"/api/v1/knowledge-bases/{missing_id}")  # 401 — still recorded
    body = client.get("/metrics").text
    assert 'route="/api/v1/knowledge-bases/{id}"' in body
    assert str(missing_id) not in body


def test_metrics_include_retrieval_and_llm_token_usage(
    client: TestClient,
    register_and_login: Callable[..., str],
    bearer: Callable[[str], dict[str, str]],
) -> None:
    token = register_and_login("metrics@example.com")
    headers = bearer(token)
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "eng", "slug": "eng"}, headers=headers
    ).json()
    kb = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    ).json()
    upload = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/documents",
        files={"file": ("handbook.md", MARKDOWN.encode(), "text/markdown")},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    while True:
        with client.app.state.db.session_scope() as session:
            job = process_next_job(
                session,
                handlers=default_handlers(
                    storage=client.app.state.storage,
                    embedding_provider=client.app.state.embedder,
                ),
                worker_id="metrics-test",
            )
        if job is None:
            break
        assert job.status == JobStatus.SUCCEEDED

    search = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/search",
        json={"query": "reset password"},
        headers=headers,
    )
    assert search.status_code == 200, search.text

    conversation = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/conversations", json={}, headers=headers
    ).json()
    answer = client.post(
        f"/api/v1/conversations/{conversation['id']}/messages",
        json={"content": "How do I reset my password?"},
        headers=headers,
    )
    assert answer.status_code == 200, answer.text

    body = client.get("/metrics").text
    # One search + one chat question = two retrieval observations.
    assert "askdocs_retrieval_duration_seconds_count 2" in body
    assert 'askdocs_llm_tokens_total{kind="prompt",model="fake-llm-v1"}' in body
    assert 'askdocs_llm_tokens_total{kind="completion",model="fake-llm-v1"}' in body
    prompt_line = next(
        line for line in body.splitlines() if 'kind="prompt"' in line and "_total" in line
    )
    assert float(prompt_line.rsplit(" ", 1)[1]) > 0


def test_job_failures_are_counted(client: TestClient) -> None:
    registry = MetricsRegistry()
    with client.app.state.db.session_scope() as session:
        JobRepository(session).enqueue(
            type="doomed", idempotency_key="doomed:1", payload={}
        )

    def failing_handler(session, job) -> None:
        raise RuntimeError("boom")

    with client.app.state.db.session_scope() as session:
        job = process_next_job(
            session,
            handlers={"doomed": failing_handler},
            worker_id="failure-worker",
            metrics=registry,
        )
    assert job is not None
    assert registry.counter_value("askdocs_job_failures_total", job_type="doomed") == 1


def test_metrics_registry_renders_histograms_and_escaped_labels() -> None:
    registry = MetricsRegistry()
    registry.increment("askdocs_things_total", 2, kind="a")
    registry.increment("askdocs_things_total", 1, kind="a")
    registry.observe("askdocs_latency_seconds", 0.2, route='/weird"route')

    text = registry.render()
    assert "# TYPE askdocs_things_total counter" in text
    assert 'askdocs_things_total{kind="a"} 3' in text
    assert 'askdocs_latency_seconds_bucket{le="0.25",route="/weird\\"route"} 1' in text
    assert 'askdocs_latency_seconds_bucket{le="+Inf",route="/weird\\"route"} 1' in text
    assert 'askdocs_latency_seconds_sum{route="/weird\\"route"} 0.2' in text
    assert 'askdocs_latency_seconds_count{route="/weird\\"route"} 1' in text


def test_route_label_collapses_only_uuid_segments() -> None:
    assert route_label(f"/api/v1/documents/{uuid.uuid4()}/retry") == (
        "/api/v1/documents/{id}/retry"
    )
    assert route_label("/api/v1/auth/login") == "/api/v1/auth/login"


# --- rate limiting -----------------------------------------------------------


def test_rate_limit_returns_429_with_retry_after(make_client) -> None:
    client = make_client(rate_limit_requests=3, rate_limit_window_seconds=60)
    for _ in range(3):
        assert client.get("/api/v1/auth/me").status_code == 401
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 429
    assert response.json() == {"detail": "Too many requests"}
    assert int(response.headers["retry-after"]) >= 1
    # The 429 still carries the observability/security headers.
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"
    body = client.get("/metrics").text
    assert 'askdocs_rate_limited_total{bucket="api"} 1' in body


def test_auth_endpoints_have_a_stricter_limit(make_client) -> None:
    client = make_client(auth_rate_limit_requests=2)
    payload = {"email": "brute@example.com", "password": "wrong-password-1"}
    for _ in range(2):
        assert client.post("/api/v1/auth/login", json=payload).status_code == 401
    response = client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 429


def test_probes_and_metrics_are_exempt_from_rate_limiting(make_client) -> None:
    client = make_client(rate_limit_requests=1)
    for _ in range(5):
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.get("/metrics").status_code == 200


def test_rate_limiting_can_be_disabled(make_client) -> None:
    client = make_client(rate_limit_enabled=False, rate_limit_requests=1)
    for _ in range(5):
        assert client.get("/api/v1/auth/me").status_code == 401


def test_rate_limiter_window_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateLimiter()
    now = [1_000.0]
    monkeypatch.setattr(observability.time, "monotonic", lambda: now[0])

    assert limiter.check("api", "client", limit=2, window_seconds=10) is None
    assert limiter.check("api", "client", limit=2, window_seconds=10) is None
    retry_after = limiter.check("api", "client", limit=2, window_seconds=10)
    assert retry_after is not None and 0 < retry_after <= 10
    # Another window, another budget.
    now[0] += 10
    assert limiter.check("api", "client", limit=2, window_seconds=10) is None


# --- security headers & upload quota ------------------------------------------


def test_security_headers_on_every_response(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'none'" in response.headers["content-security-policy"]
    # HSTS is production-only: this test app is not behind TLS.
    assert "strict-transport-security" not in response.headers


def test_hsts_header_in_production(make_client) -> None:
    client = make_client(environment="production", secret_key="p" * 40)
    response = client.get("/healthz")
    assert response.headers["strict-transport-security"] == (
        "max-age=31536000; includeSubDomains"
    )


def test_document_quota_rejects_growth_but_not_dedup(make_client) -> None:
    client = make_client(max_documents_per_kb=1)
    register = client.post(
        "/api/v1/auth/register",
        json={
            "email": "quota@example.com",
            "display_name": "Quota",
            "password": "correct-horse-battery",
        },
    )
    assert register.status_code == 201, register.text
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "quota@example.com", "password": "correct-horse-battery"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    workspace = client.post(
        "/api/v1/workspaces", json={"name": "eng", "slug": "eng"}, headers=headers
    ).json()
    kb = client.post(
        f"/api/v1/workspaces/{workspace['id']}/knowledge-bases",
        json={"name": "Handbook"},
        headers=headers,
    ).json()

    first = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/documents",
        files={"file": ("a.md", b"# A\n\nfirst document", "text/markdown")},
        headers=headers,
    )
    assert first.status_code == 201, first.text

    # Re-uploading the same bytes is a dedup hit, not growth: still allowed.
    duplicate = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/documents",
        files={"file": ("a.md", b"# A\n\nfirst document", "text/markdown")},
        headers=headers,
    )
    assert duplicate.status_code == 200, duplicate.text

    overflow = client.post(
        f"/api/v1/knowledge-bases/{kb['id']}/documents",
        files={"file": ("b.md", b"# B\n\na different document", "text/markdown")},
        headers=headers,
    )
    assert overflow.status_code == 409
    assert "maximum" in overflow.json()["detail"]
    body = client.get("/metrics").text
    assert 'askdocs_uploads_rejected_total{reason="quota"} 1' in body

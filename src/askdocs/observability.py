"""Observability primitives: request context, metrics, rate limiting.

Three concerns live here, all dependency-free so local dev and CI need no
Prometheus/Redis:

* **Request context** — ``request_id``/``trace_id`` context variables set by
  the HTTP middleware and read by the logging filter (every log record inside
  a request carries them) and by the job enqueue path (the trace id rides in
  the job payload so worker logs join the originating request's trace).
* **Metrics** — a thread-safe ``MetricsRegistry`` with counters and
  histograms, rendered in Prometheus text exposition format at ``/metrics``.
  Production can swap the scrape target for a push gateway without touching
  call sites.
* **Rate limiting** — a fixed-window in-process limiter keyed by client and
  bucket. The ``RateLimiter`` interface is the seam where a Redis-backed
  limiter slots in for multi-process deployments (S12).

``RequestContextMiddleware`` is a pure ASGI middleware (not
``BaseHTTPMiddleware``) so the context variables it sets propagate into
endpoint code and streamed responses without task-context surprises.
"""

import logging
import re
import threading
import time
import uuid
from collections.abc import Mapping
from contextvars import ContextVar, Token
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request context
# ---------------------------------------------------------------------------

_request_id: ContextVar[str | None] = ContextVar("askdocs_request_id", default=None)
_trace_id: ContextVar[str | None] = ContextVar("askdocs_trace_id", default=None)

# Header values are echoed into logs and response headers, so only a safe
# alphabet is accepted; anything else gets a fresh server-generated id.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def current_request_id() -> str | None:
    return _request_id.get()


def current_trace_id() -> str | None:
    return _trace_id.get()


def bind_trace_id(trace_id: str | None) -> Token[str | None]:
    """Bind ``trace_id`` for the current context (worker job execution)."""
    return _trace_id.set(trace_id)


def reset_trace_id(token: Token[str | None]) -> None:
    _trace_id.reset(token)


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            decoded = value.decode("latin-1")
            return decoded if _ID_RE.match(decoded) else None
    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

_DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

_UUID_SEGMENT_RE = re.compile(
    r"/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def route_label(path: str) -> str:
    """Normalise a request path for use as a metric label.

    UUID path segments become ``{id}`` so per-entity urls do not explode the
    label cardinality of the HTTP metrics.
    """
    return _UUID_SEGMENT_RE.sub("/{id}", path) or "/"


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _label_suffix(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    pairs = ",".join(
        f'{key}="{_escape_label_value(value)}"' for key, value in sorted(labels.items())
    )
    return "{" + pairs + "}"


class MetricsRegistry:
    """Thread-safe counters and histograms with Prometheus text rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]
        ] = {}

    def increment(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(
        self,
        name: str,
        value: float,
        *,
        buckets: tuple[float, ...] = _DEFAULT_BUCKETS,
        **labels: str,
    ) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            histogram = self._histograms.get(key)
            if histogram is None:
                histogram = {
                    "buckets": buckets,
                    "counts": [0] * len(buckets),
                    "sum": 0.0,
                    "count": 0,
                }
                self._histograms[key] = histogram
            histogram["sum"] += value
            histogram["count"] += 1
            for index, bound in enumerate(histogram["buckets"]):
                if value <= bound:
                    histogram["counts"][index] += 1

    def counter_value(self, name: str, **labels: str) -> float:
        """Test/introspection helper: current value of one counter series."""
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            return self._counters.get(key, 0.0)

    def render(self) -> str:
        """Prometheus text exposition format (version 0.0.4)."""
        lines: list[str] = []
        with self._lock:
            counters = sorted(self._counters.items())
            histograms = sorted(self._histograms.items())
        emitted_help: set[str] = set()
        for (name, label_items), value in counters:
            if name not in emitted_help:
                lines.append(f"# TYPE {name} counter")
                emitted_help.add(name)
            lines.append(f"{name}{_label_suffix(dict(label_items))} {value:g}")
        for (name, label_items), histogram in histograms:
            if name not in emitted_help:
                lines.append(f"# TYPE {name} histogram")
                emitted_help.add(name)
            base_labels = dict(label_items)
            cumulative = 0
            for bound, count in zip(histogram["buckets"], histogram["counts"], strict=True):
                cumulative += count
                bucket_labels = {**base_labels, "le": f"{bound:g}"}
                lines.append(f"{name}_bucket{_label_suffix(bucket_labels)} {cumulative}")
            inf_labels = {**base_labels, "le": "+Inf"}
            lines.append(f"{name}_bucket{_label_suffix(inf_labels)} {histogram['count']}")
            lines.append(f"{name}_sum{_label_suffix(base_labels)} {histogram['sum']:g}")
            lines.append(f"{name}_count{_label_suffix(base_labels)} {histogram['count']}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class RateLimiter:
    """Fixed-window in-process rate limiter.

    ``check`` returns the number of seconds until the window resets when the
    caller is over the limit, or ``None`` when the request may proceed. The
    interface is deliberately transport-shaped so a Redis implementation can
    replace it for multi-process deployments without touching the middleware.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[tuple[str, str, int], int] = {}

    def check(self, bucket: str, key: str, *, limit: int, window_seconds: float) -> float | None:
        now = time.monotonic()
        window = int(now // window_seconds)
        with self._lock:
            # Prune stale windows opportunistically so the map stays bounded.
            if len(self._windows) > 10_000:
                self._windows = {
                    k: v for k, v in self._windows.items() if k[2] >= window - 1
                }
            map_key = (bucket, key, window)
            count = self._windows.get(map_key, 0) + 1
            self._windows[map_key] = count
        if count > limit:
            retry_after = window_seconds - (now - window * window_seconds)
            return max(retry_after, 0.001)
        return None


# ---------------------------------------------------------------------------
# HTTP middleware
# ---------------------------------------------------------------------------

# Paths excluded from rate limiting: liveness/readiness probes and the metrics
# scrape must stay reachable even when a client is being throttled.
_RATE_LIMIT_EXEMPT_PREFIXES = ("/healthz", "/readyz", "/metrics")

_AUTH_BUCKET_PREFIXES = ("/api/v1/auth/login", "/api/v1/auth/register")


class RequestContextMiddleware:
    """One pure-ASGI middleware for request ids, metrics, rate limits and
    security headers.

    Order of operations per request: assign/propagate ``request_id`` and
    ``trace_id`` → rate-limit check (429 short-circuit) → run the app while
    recording status/duration → stamp response headers (ids + security
    headers) and emit the access log line.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings: Any,
        metrics: MetricsRegistry,
        rate_limiter: RateLimiter,
    ) -> None:
        self.app = app
        self.settings = settings
        self.metrics = metrics
        self.rate_limiter = rate_limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _header(scope, b"x-request-id") or uuid.uuid4().hex
        trace_id = _header(scope, b"x-trace-id") or request_id
        request_token = _request_id.set(request_id)
        trace_token = _trace_id.set(trace_id)
        try:
            await self._handle(scope, receive, send, request_id=request_id, trace_id=trace_id)
        finally:
            _request_id.reset(request_token)
            _trace_id.reset(trace_token)

    async def _handle(
        self, scope: Scope, receive: Receive, send: Send, *, request_id: str, trace_id: str
    ) -> None:
        method = scope.get("method", "?")
        path = scope.get("path", "/")
        client = (scope.get("client") or ("unknown", 0))[0]

        retry_after = self._rate_limit(path, client)
        if retry_after is not None:
            self.metrics.increment("askdocs_rate_limited_total", bucket=self._bucket(path))
            await self._respond(
                send,
                status=429,
                body=b'{"detail":"Too many requests"}',
                extra_headers=[
                    (b"retry-after", str(int(retry_after) or 1).encode()),
                    (b"content-type", b"application/json"),
                ],
                request_id=request_id,
                trace_id=trace_id,
            )
            logger.warning(
                "request rate limited",
                extra={"client": client, "path": path, "bucket": self._bucket(path)},
            )
            return

        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.extend(self._response_headers(request_id, trace_id))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.perf_counter() - started
            route = route_label(path)
            self.metrics.increment(
                "askdocs_http_requests_total", method=method, route=route, status=str(status_code)
            )
            self.metrics.observe(
                "askdocs_http_request_duration_seconds", duration, method=method, route=route
            )
            logger.info(
                "request completed",
                extra={
                    "method": method,
                    "path": path,
                    "status": status_code,
                    "duration_ms": round(duration * 1000, 2),
                    "client": client,
                },
            )

    def _bucket(self, path: str) -> str:
        if any(path.startswith(prefix) for prefix in _AUTH_BUCKET_PREFIXES):
            return "auth"
        return "api"

    def _rate_limit(self, path: str, client: str) -> float | None:
        settings = self.settings
        if not settings.rate_limit_enabled:
            return None
        if any(path.startswith(prefix) for prefix in _RATE_LIMIT_EXEMPT_PREFIXES):
            return None
        bucket = self._bucket(path)
        limit = (
            settings.auth_rate_limit_requests
            if bucket == "auth"
            else settings.rate_limit_requests
        )
        return self.rate_limiter.check(
            bucket, client, limit=limit, window_seconds=settings.rate_limit_window_seconds
        )

    def _response_headers(self, request_id: str, trace_id: str) -> list[tuple[bytes, bytes]]:
        headers = [
            (b"x-request-id", request_id.encode()),
            (b"x-trace-id", trace_id.encode()),
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
        ]
        if self.settings.environment == "production":
            headers.append(
                (b"strict-transport-security", b"max-age=31536000; includeSubDomains")
            )
        return headers

    async def _respond(
        self,
        send: Send,
        *,
        status: int,
        body: bytes,
        extra_headers: list[tuple[bytes, bytes]],
        request_id: str,
        trace_id: str,
    ) -> None:
        headers = [
            (b"content-length", str(len(body)).encode()),
            *extra_headers,
            *self._response_headers(request_id, trace_id),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


__all__ = [
    "MetricsRegistry",
    "RateLimiter",
    "RequestContextMiddleware",
    "bind_trace_id",
    "current_request_id",
    "current_trace_id",
    "reset_trace_id",
    "route_label",
]

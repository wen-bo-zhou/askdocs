"""Structured logging setup.

Every log record is emitted as a single JSON object in production shape
(``log_json=True``) so it can be shipped to a log aggregator without extra
parsing. Local development can switch to a human-readable format via
``ASKDOCS_LOG_JSON=false``.

Two filters are attached to the root handler so they apply to every record
that reaches an aggregator, regardless of which logger emitted it:

* ``RequestContextFilter`` stamps ``request_id``/``trace_id`` from the
  request context (set by the HTTP middleware, or by the worker from the job
  payload) onto every record — this is what makes one id follow a request
  through API, retrieval, model calls, and the ingestion worker.
* ``SensitiveDataFilter`` redacts credentials before a record leaves the
  process: extras whose key names a secret (password, token, authorization,
  api key, …) become ``"***"``, and bearer tokens inside free-text messages
  are masked. Redaction happens at the logging boundary so call sites can
  pass rich context without auditing every string they log.
"""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

from askdocs.observability import current_request_id, current_trace_id

_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)

# Key names whose values are never logged. Matches e.g. "password",
# "hashed_password", "access_token", "Authorization", "api_key", "secret_key".
_SENSITIVE_KEY_RE = re.compile(
    r"pass(word|phrase)?|secret|token|authorization|api[-_]?key|credential|private[-_]?key",
    re.IGNORECASE,
)

_REDACTED = "***"

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[a-z0-9._~+/=-]+")


def redact_text(text: str) -> str:
    """Mask credential-shaped substrings in free text (bearer tokens)."""
    return _BEARER_RE.sub(lambda m: m.group(1) + _REDACTED, text)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            key: (_REDACTED if _SENSITIVE_KEY_RE.search(str(key)) else _redact_value(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_value(item) for item in value)
    return value


class RequestContextFilter(logging.Filter):
    """Attach the current request/trace ids to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        request_id = current_request_id()
        trace_id = current_trace_id()
        if request_id is not None and getattr(record, "request_id", None) is None:
            record.request_id = request_id  # type: ignore[attr-defined]
        if trace_id is not None and getattr(record, "trace_id", None) is None:
            record.trace_id = trace_id  # type: ignore[attr-defined]
        return True


class SensitiveDataFilter(logging.Filter):
    """Redact secrets from the message and structured extras of a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        for key in list(record.__dict__):
            if key in _STANDARD_ATTRS or key == "message":
                continue
            value = record.__dict__[key]
            if _SENSITIVE_KEY_RE.search(key):
                record.__dict__[key] = _REDACTED
            else:
                record.__dict__[key] = _redact_value(value)
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # Pass through structured extras (e.g. logger.info("msg", extra={"request_id": ...})).
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and key not in payload:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(log_level: str = "INFO", log_json: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if log_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
    # Order matters: redact first so nothing downstream (formatters, other
    # filters, shipped output) ever sees the raw secret.
    handler.addFilter(SensitiveDataFilter())
    handler.addFilter(RequestContextFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Uvicorn loggers propagate to the root handler; avoid duplicate output.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True

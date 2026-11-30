"""Audit logging: who did what, in a queryable structured form.

Security-relevant actions (authentication attempts, document lifecycle
changes) emit one record on the dedicated ``askdocs.audit`` logger. Records
are ordinary structured log events — the ``JsonFormatter`` ships them like
everything else, and ``event_type="audit"`` lets the log pipeline route them
to a tamper-evident sink in production.

Conventions:

* ``action`` is a stable dotted verb (``auth.login``, ``document.upload``);
  dashboards and alerts key off it, so never rename one casually.
* ``outcome`` is ``success`` or ``failure``; failures include a ``reason``.
* ``request_id``/``trace_id`` are attached by ``RequestContextFilter``, so
  an audit record always joins back to the request (and its logs) that
  caused it.
* Never pass secrets here. The ``SensitiveDataFilter`` is a safety net, not
  a licence: audit fields are identifiers (user id, email, document id),
  not credentials or content.
"""

import logging
from typing import Any

audit_logger = logging.getLogger("askdocs.audit")

# ``logging.Logger.info(..., extra={...})`` refuses keys that collide with
# LogRecord attributes ("filename", "module", "process", …); such fields are
# namespaced instead of crashing the request that triggered the audit event.
_RESERVED_KEYS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message"}


def audit_event(
    action: str,
    *,
    outcome: str = "success",
    actor_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit one audit record. ``fields`` must be identifiers, not secrets."""
    extra: dict[str, Any] = {
        "event_type": "audit",
        "action": action,
        "outcome": outcome,
    }
    if actor_id is not None:
        extra["actor_id"] = actor_id
    for key, value in fields.items():
        extra[f"audit_{key}" if key in _RESERVED_KEYS else key] = value
    audit_logger.info("audit: %s %s", action, outcome, extra=extra)


__all__ = ["audit_event", "audit_logger"]

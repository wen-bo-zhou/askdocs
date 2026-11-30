"""Tests for structured logging setup."""

import json
import logging

from askdocs.logging import JsonFormatter, configure_logging


def test_json_formatter_emits_valid_json_with_extras() -> None:
    record = logging.LogRecord(
        name="askdocs.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    record.request_id = "req-123"

    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "INFO"
    assert payload["logger"] == "askdocs.test"
    assert payload["message"] == "hello world"
    assert payload["request_id"] == "req-123"
    assert "timestamp" in payload


def test_configure_logging_installs_single_root_handler() -> None:
    configure_logging("DEBUG", log_json=True)
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)

    # Reconfiguring must not accumulate handlers.
    configure_logging("INFO", log_json=False)
    assert len(logging.getLogger().handlers) == 1
    assert not isinstance(logging.getLogger().handlers[0].formatter, JsonFormatter)

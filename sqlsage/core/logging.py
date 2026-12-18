"""Structured logging on top of the standard library.

Usage::

    log = get_logger(__name__)
    log.info("query.executed", rows=12, elapsed_ms=3.4)

Events are short dotted names; context goes in keyword fields. Output is either
``logfmt``-style key=value lines (human-friendly, default) or one JSON object per
line (``logging.json: true``) for log shippers.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_FIELDS_ATTR = "sqlsage_fields"


class StructLogger:
    """Thin wrapper turning ``log.info(event, **fields)`` into a LogRecord."""

    __slots__ = ("_logger",)

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, event: str, fields: dict[str, Any]) -> None:
        if self._logger.isEnabledFor(level):
            exc_info = fields.pop("exc_info", None)
            self._logger.log(
                level, event, extra={_FIELDS_ATTR: fields}, exc_info=exc_info, stacklevel=3
            )

    def debug(self, event: str, **fields: Any) -> None:
        self._log(logging.DEBUG, event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._log(logging.INFO, event, fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._log(logging.WARNING, event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._log(logging.ERROR, event, fields)

    def exception(self, event: str, **fields: Any) -> None:
        fields.setdefault("exc_info", True)
        self._log(logging.ERROR, event, fields)


def get_logger(name: str) -> StructLogger:
    return StructLogger(logging.getLogger(name))


def _fmt_value(value: Any) -> str:
    text = str(value)
    if not text or any(ch in text for ch in ' "=\n'):
        return json.dumps(text)
    return text


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%H:%M:%S")
        fields: dict[str, Any] = getattr(record, _FIELDS_ATTR, {})
        parts = [ts, f"{record.levelname:<7}", record.name, record.getMessage()]
        parts.extend(f"{k}={_fmt_value(v)}" for k, v in fields.items())
        line = " ".join(parts)
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, _FIELDS_ATTR, {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    """Configure the ``sqlsage`` logger tree (idempotent)."""
    root = logging.getLogger("sqlsage")
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JSONFormatter() if json_output else KeyValueFormatter())
    root.addHandler(handler)
    root.propagate = False
    # sqlglot warns loudly when it falls back to a generic Command node; the
    # guard handles those cases explicitly, so the warning is just noise.
    logging.getLogger("sqlglot").setLevel(logging.ERROR)

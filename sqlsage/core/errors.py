"""Exception hierarchy.

Every error raised deliberately by SQLSage derives from :class:`SQLSageError`, so
callers (CLI, API) can catch one type and still show a precise message.
"""

from __future__ import annotations


class SQLSageError(Exception):
    """Base class for all SQLSage errors."""


class ConfigError(SQLSageError):
    """Invalid or unreadable configuration."""


class RegistryError(SQLSageError):
    """A component could not be found, registered or constructed."""


class UnsupportedDatabaseError(SQLSageError):
    """The database URL points at a backend SQLSage cannot run safely."""


class DatabaseConnectionError(SQLSageError):
    """The database could not be opened (missing file, bad URL, server down)."""


class UnsafeQueryError(SQLSageError):
    """A query was rejected by the read-only guard before reaching the database."""

    def __init__(self, reason: str, sql: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.sql = sql


class QueryExecutionError(SQLSageError):
    """The database rejected or failed to run a query."""

    def __init__(self, message: str, sql: str | None = None) -> None:
        super().__init__(message)
        self.sql = sql


class QueryTimeoutError(QueryExecutionError):
    """A query exceeded the configured statement timeout."""


class LLMError(SQLSageError):
    """The LLM backend failed or returned an unusable response."""


class IndexNotFoundError(SQLSageError):
    """A database has not been indexed yet (run ``sqlsage index`` first)."""


class SQLExtractionError(SQLSageError):
    """The model replied, but no SQL query could be found in the reply."""

    def __init__(self, message: str, raw_response: str = "") -> None:
        super().__init__(message)
        self.raw_response = raw_response

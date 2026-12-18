"""Per-database read-only connection strategies (safety layer 2) and timeouts.

Each backend knows how to

* build an SQLAlchemy engine whose connections cannot write, and
* wrap a single query in a read-only transaction with a statement timeout.

Only SQLite and PostgreSQL are supported: for any other backend we could not
guarantee layer 2, so we refuse to connect rather than run unprotected.
"""

from __future__ import annotations

import sqlite3
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Connection, Engine, make_url
from sqlalchemy.exc import ArgumentError, DBAPIError
from sqlalchemy.pool import NullPool

from sqlsage.core.errors import (
    DatabaseConnectionError,
    QueryExecutionError,
    QueryTimeoutError,
    UnsupportedDatabaseError,
)


def parse_db_url(db_url: str) -> URL:
    raw = db_url.strip()
    # SQLAlchemy dropped the "postgres://" alias Heroku-style URLs still use.
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    try:
        return make_url(raw)
    except ArgumentError as exc:
        raise DatabaseConnectionError(f"Invalid database URL {db_url!r}: {exc}") from exc


@dataclass
class QueryState:
    """Per-query mutable state shared between a backend guard and the executor."""

    timed_out: bool = False


def dialect_from_url(db_url: str) -> str:
    """sqlglot dialect name for a database URL (``sqlite`` or ``postgres``)."""
    backend = parse_db_url(db_url).get_backend_name()
    if backend == "sqlite":
        return "sqlite"
    if backend == "postgresql":
        return "postgres"
    raise UnsupportedDatabaseError(
        f"Unsupported database backend {backend!r}. SQLSage supports SQLite and PostgreSQL, "
        "the backends for which it can enforce read-only connections."
    )


class ReadOnlyBackend(ABC):
    dialect: str
    #: Whether to request a server-side cursor so ``fetchmany`` bounds memory.
    stream_results: bool = False

    def __init__(self, url: URL) -> None:
        self.url = url

    @abstractmethod
    def create_engine(self) -> Engine: ...

    @abstractmethod
    @contextmanager
    def guarded(self, conn: Connection, timeout_s: float) -> Iterator[QueryState]:
        """Run the body inside a read-only transaction bounded by ``timeout_s``."""

    @abstractmethod
    def explain_sql(self, sql: str) -> str: ...

    def translate_error(self, exc: DBAPIError, sql: str, *, timed_out: bool) -> Exception:
        message = str(exc.orig) if exc.orig is not None else str(exc)
        if timed_out:
            return QueryTimeoutError(f"Query timed out: {message}", sql)
        return QueryExecutionError(message, sql)


#: Pragmas that only read schema metadata (used by introspection). Anything
#: else — including re-setting query_only — is denied by the authorizer.
SQLITE_READ_PRAGMAS = frozenset(
    {
        "table_info", "table_xinfo", "table_list", "foreign_key_list", "index_list",
        "index_info", "index_xinfo", "database_list", "collation_list", "function_list",
    }
)  # fmt: skip
#: Setting pragmas that may be *read* (no value given) — SQLAlchemy reads
#: read_uncommitted on connect. Assigning any of them is denied.
SQLITE_READABLE_SETTINGS = frozenset(
    {"read_uncommitted", "query_only", "foreign_keys", "encoding", "user_version",
     "schema_version", "compile_options"}
)  # fmt: skip

_SQLITE_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),  # WITH RECURSIVE
        # The driver's own BEGIN/ROLLBACK; harmless on a read-only connection.
        sqlite3.SQLITE_TRANSACTION,
        sqlite3.SQLITE_SAVEPOINT,
    }
)


def _sqlite_read_only_authorizer(
    action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None
) -> int:
    if action in _SQLITE_ALLOWED_ACTIONS:
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA:
        pragma = (arg1 or "").lower()
        if pragma in SQLITE_READ_PRAGMAS:
            return sqlite3.SQLITE_OK
        if pragma in SQLITE_READABLE_SETTINGS and arg2 is None:
            return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class SQLiteBackend(ReadOnlyBackend):
    """``mode=ro`` URI + ``PRAGMA query_only`` + an authorizer + a progress-handler timeout."""

    dialect = "sqlite"
    #: Progress handler granularity, in SQLite VM instructions.
    _PROGRESS_STEPS = 1000

    def __init__(self, url: URL) -> None:
        super().__init__(url)
        database = url.database
        if not database or database == ":memory:" or database.startswith("file::memory:"):
            raise UnsupportedDatabaseError(
                "In-memory SQLite databases cannot be queried read-only; use a database file."
            )
        path = Path(database).expanduser()
        if not path.is_file():
            # mode=ro would fail too, but this message is clearer — and we must
            # never let a default-mode connect silently create an empty file.
            raise DatabaseConnectionError(f"SQLite database file not found: {path}")
        self.path = path.resolve()
        # as_uri() percent-encodes spaces/special characters (Windows paths included).
        self._uri = self.path.as_uri() + "?mode=ro"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        # mode=ro alone is not enough: ATTACH opens *other* files read-write
        # (creating them), and query_only can be switched back off. The
        # authorizer closes both holes at statement-compile time.
        conn.set_authorizer(_sqlite_read_only_authorizer)
        return conn

    def create_engine(self) -> Engine:
        # NullPool: connections are cheap, and it avoids sharing a connection
        # (and its progress handler) across API worker threads.
        return create_engine("sqlite://", creator=self._connect, poolclass=NullPool)

    @contextmanager
    def guarded(self, conn: Connection, timeout_s: float) -> Iterator[QueryState]:
        raw = conn.connection.dbapi_connection
        if not isinstance(raw, sqlite3.Connection):  # pragma: no cover - defensive
            raise QueryExecutionError("Unexpected SQLite driver connection type")
        deadline = time.monotonic() + timeout_s
        state = QueryState()

        def _on_progress() -> int:
            if time.monotonic() > deadline:
                state.timed_out = True
                return 1  # non-zero aborts the statement with "interrupted"
            return 0

        raw.set_progress_handler(_on_progress, self._PROGRESS_STEPS)
        try:
            yield state
        finally:
            raw.set_progress_handler(None, 0)

    def explain_sql(self, sql: str) -> str:
        # EXPLAIN QUERY PLAN compiles the statement (resolving every table and
        # column) without running it.
        return f"EXPLAIN QUERY PLAN {sql}"


class PostgresBackend(ReadOnlyBackend):
    """Read-only sessions *and* per-transaction ``READ ONLY`` + ``statement_timeout``."""

    dialect = "postgres"
    stream_results = True
    QUERY_CANCELED = "57014"

    def __init__(self, url: URL) -> None:
        # Bare "postgresql://" defaults to psycopg2 in SQLAlchemy; we ship psycopg 3.
        if url.drivername == "postgresql":
            url = url.set(drivername="postgresql+psycopg")
        super().__init__(url)

    def connect_args(self) -> dict[str, Any]:
        return {"options": "-c default_transaction_read_only=on"}

    def create_engine(self) -> Engine:
        try:
            return create_engine(self.url, connect_args=self.connect_args(), pool_pre_ping=True)
        except ImportError as exc:
            raise DatabaseConnectionError(
                f"PostgreSQL driver not installed ({exc}); run: pip install 'sqlsage[postgres]'"
            ) from exc

    def session_statements(self, timeout_s: float) -> list[str]:
        timeout_ms = max(1, int(timeout_s * 1000))
        return [
            "SET TRANSACTION READ ONLY",
            f"SET LOCAL statement_timeout = {timeout_ms}",
            f"SET LOCAL idle_in_transaction_session_timeout = {max(timeout_ms * 2, 1000)}",
        ]

    @contextmanager
    def guarded(self, conn: Connection, timeout_s: float) -> Iterator[QueryState]:
        # Must run first in the transaction, before any query. The server
        # enforces the timeout; translate_error() recognises its SQLSTATE.
        for statement in self.session_statements(timeout_s):
            conn.exec_driver_sql(statement)
        yield QueryState()

    def explain_sql(self, sql: str) -> str:
        # Plain EXPLAIN (no ANALYZE) plans the query without executing it.
        return f"EXPLAIN {sql}"

    def translate_error(self, exc: DBAPIError, sql: str, *, timed_out: bool) -> Exception:
        code = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
        return super().translate_error(exc, sql, timed_out=timed_out or code == self.QUERY_CANCELED)


def backend_for(db_url: str) -> ReadOnlyBackend:
    url = parse_db_url(db_url)
    dialect = dialect_from_url(db_url)
    if dialect == "sqlite":
        return SQLiteBackend(url)
    return PostgresBackend(url)

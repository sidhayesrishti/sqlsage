"""PostgreSQL read-only strategy.

Unit tests use fakes so no server is needed. The integration test at the bottom
runs only when ``SQLSAGE_TEST_PG_URL`` points at a disposable database.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from sqlsage.core.errors import QueryExecutionError, QueryTimeoutError, UnsafeQueryError
from sqlsage.execution import backends
from sqlsage.execution.backends import PostgresBackend, backend_for, dialect_from_url, parse_db_url


class FakeConn:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def exec_driver_sql(self, sql: str, *_: Any, **__: Any) -> None:
        self.statements.append(sql)


@pytest.mark.parametrize(
    ("url", "dialect"),
    [
        ("sqlite:///x.db", "sqlite"),
        ("sqlite+pysqlite:///x.db", "sqlite"),
        ("postgresql://u:p@h/db", "postgres"),
        ("postgresql+psycopg://u:p@h/db", "postgres"),
        ("postgres://u:p@h/db", "postgres"),
    ],
)
def test_dialect_from_url(url: str, dialect: str) -> None:
    assert dialect_from_url(url) == dialect


def test_bare_postgresql_url_uses_psycopg3() -> None:
    backend = backend_for("postgresql://u:p@localhost:5432/db")
    assert isinstance(backend, PostgresBackend)
    assert backend.url.drivername == "postgresql+psycopg"


def test_explicit_driver_is_kept() -> None:
    backend = PostgresBackend(parse_db_url("postgresql+psycopg2://u:p@h/db"))
    assert backend.url.drivername == "postgresql+psycopg2"


def test_connect_args_force_read_only_sessions() -> None:
    backend = PostgresBackend(parse_db_url("postgresql://u:p@h/db"))
    assert "default_transaction_read_only=on" in backend.connect_args()["options"]


def test_engine_created_with_read_only_connect_args(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_create_engine(url: Any, **kwargs: Any) -> str:
        captured["url"] = url
        captured.update(kwargs)
        return "engine"

    monkeypatch.setattr(backends, "create_engine", fake_create_engine)
    backend = PostgresBackend(parse_db_url("postgresql://u:p@h/db"))
    assert backend.create_engine() == "engine"
    assert captured["connect_args"]["options"] == "-c default_transaction_read_only=on"


def test_guard_sets_read_only_transaction_and_timeout_first() -> None:
    backend = PostgresBackend(parse_db_url("postgresql://u:p@h/db"))
    conn = FakeConn()
    with backend.guarded(conn, timeout_s=2.5) as state:  # type: ignore[arg-type]
        conn.exec_driver_sql("SELECT 1")
    assert conn.statements[0] == "SET TRANSACTION READ ONLY"
    assert "SET LOCAL statement_timeout = 2500" in conn.statements
    assert conn.statements[-1] == "SELECT 1"
    assert state.timed_out is False


def test_query_canceled_maps_to_timeout() -> None:
    from sqlalchemy.exc import DBAPIError

    class CanceledError(Exception):
        sqlstate = "57014"

    backend = PostgresBackend(parse_db_url("postgresql://u:p@h/db"))
    err = DBAPIError(
        "SELECT pg_sleep(10)", None, CanceledError("canceling statement due to timeout")
    )
    assert isinstance(backend.translate_error(err, "q", timed_out=False), QueryTimeoutError)

    class UndefinedColumnError(Exception):
        sqlstate = "42703"

    err = DBAPIError("SELECT x", None, UndefinedColumnError("column x does not exist"))
    translated = backend.translate_error(err, "q", timed_out=False)
    assert type(translated) is QueryExecutionError


PG_URL = os.environ.get("SQLSAGE_TEST_PG_URL")


@pytest.mark.postgres
@pytest.mark.skipif(not PG_URL, reason="set SQLSAGE_TEST_PG_URL to run Postgres integration tests")
def test_postgres_integration_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlsage.execution import safe_executor as executor_module
    from sqlsage.execution.safe_executor import SafeExecutor

    assert PG_URL is not None
    with SafeExecutor(PG_URL, timeout_s=1) as ex:
        assert ex.execute("SELECT 1 AS one").rows == [[1]]
        with pytest.raises(UnsafeQueryError):
            ex.execute("CREATE TABLE sqlsage_should_not_exist (x int)")
        with pytest.raises(QueryTimeoutError):
            ex.execute("SELECT pg_sleep(5)")

    monkeypatch.setattr(executor_module, "check_read_only", lambda *_a, **_k: None)
    with SafeExecutor(PG_URL) as ex, pytest.raises(QueryExecutionError, match="read-only"):
        ex.execute("CREATE TABLE sqlsage_should_not_exist (x int)")

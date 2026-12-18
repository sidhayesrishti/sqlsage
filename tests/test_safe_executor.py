"""SafeExecutor: guard + read-only connection + resource limits."""

from __future__ import annotations

import datetime as dt
import decimal
import sqlite3
import uuid
from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import (
    DatabaseConnectionError,
    QueryExecutionError,
    QueryTimeoutError,
    UnsafeQueryError,
    UnsupportedDatabaseError,
)
from sqlsage.execution import safe_executor as executor_module
from sqlsage.execution.safe_executor import SafeExecutor, to_jsonable
from tests.conftest import make_store_db


def _table_counts(db: Path) -> dict[str, int]:
    conn = sqlite3.connect(db)
    try:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
    finally:
        conn.close()


@pytest.fixture
def executor(store_url: str) -> SafeExecutor:
    ex = SafeExecutor(store_url, row_limit=1000, timeout_s=5)
    yield ex
    ex.close()


# -- happy path ---------------------------------------------------------------


def test_select_returns_columns_and_rows(executor: SafeExecutor) -> None:
    result = executor.execute(
        "SELECT first_name, country FROM customers WHERE country = 'Germany' ORDER BY first_name"
    )
    assert result.columns == ["first_name", "country"]
    assert result.rows == [["Ana", "Germany"], ["Dana", "Germany"]]
    assert result.row_count == 2
    assert not result.truncated
    assert result.elapsed_ms >= 0


def test_join_and_aggregate(executor: SafeExecutor) -> None:
    result = executor.execute(
        """
        SELECT c.country, SUM(oi.quantity * p.unit_price) AS revenue
        FROM customers c
        JOIN orders o ON o.customer_id = c.customer_id
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products p ON p.product_id = oi.product_id
        GROUP BY c.country ORDER BY revenue DESC
        """
    )
    assert result.rows[0][0] == "Germany"
    assert result.rows[0][1] == pytest.approx(1200 + 2 * 25.5 + 10 * 3.25)


def test_like_with_percent_is_not_treated_as_placeholder(executor: SafeExecutor) -> None:
    result = executor.execute("SELECT name FROM products WHERE name LIKE '%o%' ORDER BY name")
    assert [r[0] for r in result.rows] == ["Laptop", "Mouse", "Notebook"]


def test_empty_result(executor: SafeExecutor) -> None:
    result = executor.execute("SELECT * FROM customers WHERE country = 'Atlantis'")
    assert result.rows == []
    assert result.row_count == 0
    assert result.columns == ["customer_id", "first_name", "email", "country"]


def test_dialect_detection(executor: SafeExecutor) -> None:
    assert executor.dialect == "sqlite"


def test_from_config(store_url: str) -> None:
    cfg = SQLSageConfig()
    cfg.execution.row_limit = 7
    cfg.execution.timeout_s = 3
    with SafeExecutor.from_config(cfg, db_url=store_url) as ex:
        assert ex.row_limit == 7
        assert ex.timeout_s == 3


def test_from_config_requires_url() -> None:
    with pytest.raises(DatabaseConnectionError, match="No database URL"):
        SafeExecutor.from_config(SQLSageConfig())


# -- row limit -----------------------------------------------------------------

RANGE_SQL = (
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < {n}) SELECT n FROM r"
)


def test_row_limit_truncates(store_url: str) -> None:
    with SafeExecutor(store_url, row_limit=10) as ex:
        result = ex.execute(RANGE_SQL.format(n=50))
    assert result.row_count == 10
    assert result.truncated
    assert [r[0] for r in result.rows] == list(range(1, 11))


def test_row_limit_exact_boundary_not_truncated(store_url: str) -> None:
    with SafeExecutor(store_url, row_limit=10) as ex:
        result = ex.execute(RANGE_SQL.format(n=10))
    assert result.row_count == 10
    assert not result.truncated


def test_per_call_row_limit_override(executor: SafeExecutor) -> None:
    result = executor.execute(RANGE_SQL.format(n=100), row_limit=3)
    assert result.row_count == 3
    assert result.truncated


def test_default_row_limit_is_1000(store_url: str) -> None:
    with SafeExecutor(store_url) as ex:
        result = ex.execute(RANGE_SQL.format(n=5000))
    assert result.row_count == 1000
    assert result.truncated


# -- timeout -------------------------------------------------------------------


def test_timeout_aborts_runaway_query(store_url: str) -> None:
    with SafeExecutor(store_url, timeout_s=0.3) as ex:
        with pytest.raises(QueryTimeoutError, match="timed out"):
            # Infinite recursive CTE; COUNT forces full evaluation.
            ex.execute(
                "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) "
                "SELECT COUNT(*) FROM r"
            )
        # The connection is usable again afterwards.
        assert ex.execute("SELECT 1").rows == [[1]]


# -- safety ------------------------------------------------------------------------

DESTRUCTIVE = [
    "DELETE FROM customers",
    "UPDATE customers SET country = 'Nowhere'",
    "INSERT INTO customers VALUES (99, 'Eve', NULL, NULL)",
    "DROP TABLE orders",
    "CREATE TABLE stolen AS SELECT * FROM customers",
    "ALTER TABLE customers ADD COLUMN pwned INT",
    "PRAGMA query_only = OFF",
    "SELECT 1; DELETE FROM customers",
]


@pytest.mark.parametrize("sql", DESTRUCTIVE)
def test_guard_rejects_destructive_sql_and_data_is_untouched(
    executor: SafeExecutor, store_db: Path, sql: str
) -> None:
    before = _table_counts(store_db)
    with pytest.raises(UnsafeQueryError):
        executor.execute(sql)
    with pytest.raises(UnsafeQueryError):
        executor.explain(sql)
    assert _table_counts(store_db) == before


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "UPDATE customers SET country = 'Nowhere'",
        "INSERT INTO customers VALUES (99, 'Eve', NULL, NULL)",
        "DROP TABLE orders",
        "CREATE TABLE stolen (x INT)",
    ],
)
def test_read_only_connection_blocks_writes_even_if_guard_is_bypassed(
    store_url: str, store_db: Path, sql: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth: disable layer 1 and check layer 2 still holds."""
    monkeypatch.setattr(executor_module, "check_read_only", lambda *_a, **_k: None)
    before = _table_counts(store_db)
    with (
        SafeExecutor(store_url) as ex,
        pytest.raises(QueryExecutionError, match=r"readonly|not authorized"),
    ):
        ex.execute(sql)
    assert _table_counts(store_db) == before


@pytest.mark.parametrize("sql", ["DELETE FROM customers", "DROP TABLE orders"])
def test_mode_ro_alone_blocks_writes(store_db: Path, sql: str) -> None:
    """The URI-level read-only flag holds even without the authorizer."""
    from sqlsage.execution.backends import SQLiteBackend, parse_db_url

    backend = SQLiteBackend(parse_db_url(f"sqlite:///{store_db.as_posix()}"))
    conn = sqlite3.connect(backend._uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(sql)
    finally:
        conn.close()


def test_query_only_pragma_cannot_be_disabled(
    store_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module, "check_read_only", lambda *_a, **_k: None)
    with SafeExecutor(store_url) as ex, pytest.raises(QueryExecutionError, match="not authorized"):
        ex.execute("PRAGMA query_only = OFF")


@pytest.mark.parametrize(
    "template",
    [
        # Without the authorizer, ATTACH opens (and creates) the target read-write
        # even on a mode=ro connection — found while writing these tests.
        "ATTACH DATABASE '{path}' AS exfil",
        "VACUUM INTO '{path}'",
    ],
)
def test_cannot_create_files_even_if_guard_is_bypassed(
    store_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, template: str
) -> None:
    monkeypatch.setattr(executor_module, "check_read_only", lambda *_a, **_k: None)
    target = tmp_path / "exfil.db"
    with SafeExecutor(store_url) as ex, pytest.raises(QueryExecutionError):
        ex.execute(template.format(path=target.as_posix()))
    assert not target.exists()


def test_load_extension_denied_even_if_guard_is_bypassed(
    store_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module, "check_read_only", lambda *_a, **_k: None)
    with SafeExecutor(store_url) as ex, pytest.raises(QueryExecutionError):
        ex.execute("SELECT load_extension('evil')")


def test_introspection_pragmas_still_work(store_url: str) -> None:
    """Schema introspection (Phase 2) needs read-only pragmas on the same engine."""
    from sqlalchemy import inspect

    with SafeExecutor(store_url) as ex:
        insp = inspect(ex.engine)
        assert set(insp.get_table_names()) == {"customers", "products", "orders", "order_items"}
        fks = insp.get_foreign_keys("order_items")
        assert {fk["referred_table"] for fk in fks} == {"orders", "products"}
        assert ex.execute("SELECT name FROM pragma_table_info('customers')").row_count == 4


# -- explain -------------------------------------------------------------------


def test_explain_accepts_valid_query(executor: SafeExecutor) -> None:
    executor.explain("SELECT c.first_name FROM customers c JOIN orders o USING (customer_id)")


def test_explain_reports_unknown_column(executor: SafeExecutor) -> None:
    with pytest.raises(QueryExecutionError, match="no such column") as info:
        executor.explain("SELECT nonexistent FROM customers")
    assert info.value.sql == "SELECT nonexistent FROM customers"


def test_explain_reports_unknown_table(executor: SafeExecutor) -> None:
    with pytest.raises(QueryExecutionError, match="no such table"):
        executor.explain("SELECT * FROM invoices")


def test_execution_error_is_wrapped(executor: SafeExecutor) -> None:
    with pytest.raises(QueryExecutionError, match="no such column"):
        executor.execute("SELECT missing_col FROM customers")


# -- connection handling -----------------------------------------------------------


def test_missing_sqlite_file_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    with pytest.raises(DatabaseConnectionError, match="not found"):
        SafeExecutor(f"sqlite:///{missing.as_posix()}")
    assert not missing.exists()


def test_in_memory_sqlite_rejected() -> None:
    with pytest.raises(UnsupportedDatabaseError):
        SafeExecutor("sqlite://")
    with pytest.raises(UnsupportedDatabaseError):
        SafeExecutor("sqlite:///:memory:")


def test_unsupported_backend_rejected() -> None:
    with pytest.raises(UnsupportedDatabaseError, match="mysql"):
        SafeExecutor("mysql://u:p@localhost/db")


def test_invalid_url() -> None:
    with pytest.raises(DatabaseConnectionError, match="Invalid database URL"):
        SafeExecutor("not a url")


def test_path_with_spaces_and_special_chars(tmp_path: Path) -> None:
    folder = tmp_path / "my data #1"
    folder.mkdir()
    db = make_store_db(folder / "store copy.db")
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        assert ex.execute("SELECT COUNT(*) FROM customers").rows == [[4]]


def test_invalid_limits_rejected(store_url: str) -> None:
    with pytest.raises(ValueError, match="row_limit"):
        SafeExecutor(store_url, row_limit=0)
    with pytest.raises(ValueError, match="timeout_s"):
        SafeExecutor(store_url, timeout_s=0)


# -- value normalisation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (3, 3),
        (1.5, 1.5),
        (float("nan"), "nan"),
        (decimal.Decimal("12.00"), 12),
        (decimal.Decimal("12.50"), 12.5),
        (dt.date(2024, 1, 2), "2024-01-02"),
        (dt.datetime(2024, 1, 2, 3, 4, 5), "2024-01-02T03:04:05"),
        (dt.timedelta(minutes=1), 60.0),
        (uuid.UUID(int=1), "00000000-0000-0000-0000-000000000001"),
        (b"\x00\x01", "base64:AAE="),
        ([decimal.Decimal("1"), "a"], [1, "a"]),
    ],
)
def test_to_jsonable(value: object, expected: object) -> None:
    assert to_jsonable(value) == expected

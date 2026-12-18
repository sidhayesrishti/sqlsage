"""The static read-only guard (safety layer 1)."""

from __future__ import annotations

import pytest

from sqlsage.core.errors import UnsafeQueryError
from sqlsage.execution.guard import check_read_only, is_read_only

ALLOWED = [
    ("sqlite", "SELECT 1"),
    ("sqlite", "select * from customers"),
    ("sqlite", "SELECT * FROM customers;"),
    ("sqlite", "  SELECT name FROM products WHERE name LIKE '%top%'  ;  "),
    ("sqlite", "WITH c AS (SELECT * FROM customers) SELECT COUNT(*) FROM c"),
    ("sqlite", "SELECT country FROM customers UNION SELECT category FROM products"),
    ("sqlite", "SELECT 1 INTERSECT SELECT 1"),
    ("sqlite", "SELECT 1 EXCEPT SELECT 2"),
    ("sqlite", "(SELECT 1)"),
    ("sqlite", "SELECT a.x FROM (SELECT 1 AS x) AS a"),
    (
        "sqlite",
        "SELECT ROW_NUMBER() OVER (PARTITION BY country ORDER BY customer_id) FROM customers",
    ),
    (
        "sqlite",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT * FROM r",
    ),
    ("sqlite", "SELECT 'DROP TABLE customers' AS not_a_statement"),
    ("sqlite", "SELECT 1 -- ; DROP TABLE customers"),
    ("sqlite", "SELECT * FROM pragma_table_info('customers')"),
    ("postgres", "SELECT now()::date, COUNT(*) FROM orders GROUP BY 1"),
    ("postgres", "SELECT * FROM orders ORDER BY order_date DESC LIMIT 10 OFFSET 5"),
]

REJECTED = [
    # DML
    ("sqlite", "INSERT INTO customers VALUES (9, 'x', NULL, NULL)"),
    ("sqlite", "UPDATE customers SET country = 'X'"),
    ("sqlite", "DELETE FROM customers"),
    ("sqlite", "REPLACE INTO customers VALUES (1, 'x', NULL, NULL)"),
    ("sqlite", "INSERT INTO customers SELECT * FROM customers"),
    ("postgres", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE"),
    # DDL
    ("sqlite", "DROP TABLE customers"),
    ("sqlite", "CREATE TABLE evil (x INT)"),
    ("sqlite", "CREATE TABLE evil AS SELECT * FROM customers"),
    ("sqlite", "ALTER TABLE customers ADD COLUMN y INT"),
    ("sqlite", "CREATE INDEX ix ON customers(country)"),
    ("sqlite", "CREATE VIEW v AS SELECT 1"),
    ("postgres", "TRUNCATE orders"),
    ("postgres", "COMMENT ON TABLE orders IS 'x'"),
    # Engine / session control
    ("sqlite", "PRAGMA writable_schema = ON"),
    ("sqlite", "PRAGMA query_only = OFF"),
    ("sqlite", "ATTACH DATABASE 'other.db' AS other"),
    ("sqlite", "DETACH DATABASE other"),
    ("sqlite", "VACUUM"),
    ("sqlite", "REINDEX"),
    ("sqlite", "ANALYZE"),
    ("sqlite", "BEGIN"),
    ("sqlite", "COMMIT"),
    ("postgres", "SET search_path TO evil"),
    ("postgres", "SET TRANSACTION READ WRITE"),
    ("postgres", "GRANT ALL ON orders TO public"),
    ("postgres", "COPY orders TO '/tmp/orders.csv'"),
    ("postgres", "CALL do_things()"),
    ("postgres", "DO $$ BEGIN DELETE FROM orders; END $$"),
    ("postgres", "LOCK TABLE orders"),
    ("postgres", "EXPLAIN ANALYZE DELETE FROM orders"),
    # Multiple statements / stacked queries
    ("sqlite", "SELECT 1; DROP TABLE customers"),
    ("sqlite", "SELECT 1; SELECT 2"),
    ("sqlite", "SELECT 1;\n-- comment\nDELETE FROM customers;"),
    # Writes hidden inside a SELECT
    ("postgres", "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d"),
    ("postgres", "WITH u AS (UPDATE orders SET status='x' RETURNING *) SELECT 1"),
    ("postgres", "SELECT * INTO stolen FROM customers"),
    ("postgres", "SELECT * FROM orders FOR UPDATE"),
    # Side-effecting functions
    ("sqlite", "SELECT load_extension('/tmp/evil.so')"),
    ("sqlite", "SELECT writefile('/tmp/x', 'y')"),
    ("postgres", "SELECT pg_read_file('/etc/passwd')"),
    ("postgres", "SELECT nextval('orders_order_id_seq')"),
    ("postgres", "SELECT set_config('default_transaction_read_only', 'off', false)"),
    ("postgres", "SELECT pg_advisory_lock(1)"),
    ("postgres", "SELECT lo_import('/etc/passwd')"),
    ("postgres", "SELECT * FROM dblink('host=evil', 'DELETE FROM x') AS t(a int)"),
    ("postgres", "SELECT pg_terminate_backend(123)"),
    # Not a query at all
    ("sqlite", ""),
    ("sqlite", "   "),
    ("sqlite", "-- just a comment"),
    ("sqlite", ";;"),
    ("sqlite", "VALUES (1)"),
    ("sqlite", "SELECT FROM WHERE"),
]


@pytest.mark.parametrize(("dialect", "sql"), ALLOWED)
def test_allows_read_only_queries(dialect: str, sql: str) -> None:
    check_read_only(sql, dialect)
    assert is_read_only(sql, dialect)


@pytest.mark.parametrize(("dialect", "sql"), REJECTED)
def test_rejects_destructive_or_invalid_sql(dialect: str, sql: str) -> None:
    with pytest.raises(UnsafeQueryError) as info:
        check_read_only(sql, dialect)
    assert info.value.reason
    assert not is_read_only(sql, dialect)


def test_rejection_reason_is_actionable() -> None:
    with pytest.raises(UnsafeQueryError, match="exactly one statement"):
        check_read_only("SELECT 1; SELECT 2", "sqlite")
    with pytest.raises(UnsafeQueryError, match="Only SELECT / WITH"):
        check_read_only("DELETE FROM customers", "sqlite")
    with pytest.raises(UnsafeQueryError, match=r"SELECT \.\.\. INTO"):
        check_read_only("SELECT * INTO x FROM customers", "postgres")
    with pytest.raises(UnsafeQueryError, match=r"load_extension\(\) is not allowed"):
        check_read_only("SELECT load_extension('x')", "sqlite")


def test_error_carries_sql() -> None:
    with pytest.raises(UnsafeQueryError) as info:
        check_read_only("DROP TABLE x", "sqlite")
    assert info.value.sql == "DROP TABLE x"

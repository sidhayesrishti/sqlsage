"""Phase 4: parsing/transpiling, static schema check, EXPLAIN validation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.registry import default_registry
from sqlsage.core.types import IssueKind, SchemaInfo
from sqlsage.execution import SafeExecutor
from sqlsage.schema.introspect import introspect
from sqlsage.validation import (
    DefaultValidator,
    SQLParseError,
    check_schema,
    issue_from_db_error,
    parse_sql,
)
from sqlsage.validation.parser import clean_message


@pytest.fixture(scope="module")
def executor(chinook_db: Path) -> Iterator[SafeExecutor]:
    with SafeExecutor(f"sqlite:///{chinook_db}") as ex:
        yield ex


@pytest.fixture(scope="module")
def schema(executor: SafeExecutor) -> SchemaInfo:
    return introspect(executor)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def test_parse_keeps_target_dialect_sql_verbatim() -> None:
    sql = "select  Name\nFROM Track   where TrackId = 1"
    parsed = parse_sql(sql, "sqlite")
    assert parsed.sql == sql
    assert parsed.transpiled_from is None


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT TOP 5 Name FROM Track", "SELECT Name FROM Track LIMIT 5"),
    ],
)
def test_parse_transpiles_other_dialects(sql: str, expected: str) -> None:
    parsed = parse_sql(sql, "sqlite")
    assert parsed.sql == expected
    assert parsed.transpiled_from == "tsql"


@pytest.mark.parametrize(
    "sql", ["SELECT FROM WHERE", "SELEC Name FROM Track", "SELECT 1; SELECT 2"]
)
def test_parse_errors(sql: str) -> None:
    with pytest.raises(SQLParseError):
        parse_sql(sql, "sqlite")


def test_clean_message_strips_ansi() -> None:
    assert clean_message("Line 1\n  SELECT \x1b[4mFROM\x1b[0m x") == "Line 1 SELECT FROM x"


# ---------------------------------------------------------------------------
# static schema check
# ---------------------------------------------------------------------------

VALID = [
    "SELECT Name FROM Track",
    "SELECT name FROM track",  # case-insensitive
    "SELECT t.Name, g.Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId",
    "SELECT Name FROM Track WHERE GenreId IN (SELECT GenreId FROM Genre WHERE Name = 'Jazz')",
    # correlated subquery referencing the outer alias, unqualified inner column
    "SELECT a.Name FROM Artist a WHERE EXISTS "
    "(SELECT 1 FROM Album WHERE Album.ArtistId = a.ArtistId AND Title LIKE '%x%')",
    # correlated, unqualified outer column
    "SELECT Name FROM Track WHERE Milliseconds > (SELECT AVG(Milliseconds) FROM Track t2 "
    "WHERE t2.AlbumId = AlbumId)",
    # CTE and derived table outputs
    "WITH t AS (SELECT CustomerId AS cid, COUNT(*) AS n FROM Invoice GROUP BY CustomerId) "
    "SELECT c.FirstName, t.n FROM Customer c JOIN t ON t.cid = c.CustomerId ORDER BY n DESC",
    "SELECT x.total FROM (SELECT SUM(Total) AS total FROM Invoice) x",
    "SELECT x.Name FROM (SELECT * FROM Track) x",
    # select aliases in GROUP BY / HAVING / ORDER BY
    "SELECT BillingCountry AS c, SUM(Total) AS s FROM Invoice GROUP BY c HAVING s > 10 ORDER BY s",
    "SELECT * FROM Track JOIN Album USING (AlbumId) WHERE AlbumId = 1",
    "SELECT rowid, Name FROM Genre",
    "SELECT Name FROM Track UNION SELECT Name FROM Artist ORDER BY Name",
    "SELECT COUNT(*) FROM Track",
    "SELECT e.FirstName, m.FirstName FROM Employee e LEFT JOIN Employee m "
    "ON m.EmployeeId = e.ReportsTo",
    "SELECT strftime('%Y', InvoiceDate) AS y, COUNT(*) FROM Invoice GROUP BY y",
]


@pytest.mark.parametrize("sql", VALID)
def test_schema_check_accepts_valid_sql(sql: str, schema: SchemaInfo) -> None:
    assert check_schema(parse_sql(sql, "sqlite").expression, schema) == []


INVALID = [
    ("SELECT Name FROM Songs", IssueKind.UNKNOWN_TABLE, "Songs", "does not exist"),
    ("SELECT Name FROM Tracks", IssueKind.UNKNOWN_TABLE, "Tracks", "Did you mean Track"),
    ("SELECT Length FROM Track", IssueKind.UNKNOWN_COLUMN, "Length", "Columns of Track"),
    ("SELECT Milisecond FROM Track", IssueKind.UNKNOWN_COLUMN, "Milisecond", "Milliseconds"),
    ("SELECT t.Length FROM Track t", IssueKind.UNKNOWN_COLUMN, "Track.Length", "Columns of Track"),
    ("SELECT Title FROM Track", IssueKind.UNKNOWN_COLUMN, "Title", "It exists in Album"),
    (
        'SELECT FirstName FROM Customer WHERE Country = "Germany"',
        IssueKind.UNKNOWN_COLUMN,
        "Germany",
        "single quotes",
    ),
    ("SELECT Track.Name FROM Track t", IssueKind.UNKNOWN_TABLE, "Track", "use the alias"),
    ("SELECT g.Name FROM Track t", IssueKind.UNKNOWN_TABLE, "g", "not a table or alias"),
    (
        "SELECT Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId",
        IssueKind.AMBIGUOUS_COLUMN,
        "Name",
        "Track.Name, Genre.Name",
    ),
    (
        "WITH t AS (SELECT CustomerId AS cid FROM Invoice) SELECT t.zz FROM t",
        IssueKind.UNKNOWN_COLUMN,
        "zz",
        "it returns: cid",
    ),
    (
        "SELECT Name FROM Track WHERE GenreId IN (SELECT Genre_Id FROM Genre)",
        IssueKind.UNKNOWN_COLUMN,
        "Genre_Id",
        "GenreId",
    ),
]


@pytest.mark.parametrize(("sql", "kind", "identifier", "fragment"), INVALID)
def test_schema_check_reports_issues(
    sql: str, kind: IssueKind, identifier: str, fragment: str, schema: SchemaInfo
) -> None:
    issues = check_schema(parse_sql(sql, "sqlite").expression, schema)
    assert len(issues) == 1, issues
    assert issues[0].kind is kind
    assert issues[0].identifier == identifier
    assert fragment in issues[0].message


def test_schema_check_dedupes_and_reports_several(schema: SchemaInfo) -> None:
    sql = "SELECT Foo, Foo, Bar FROM Track WHERE Foo > 1"
    issues = check_schema(parse_sql(sql, "sqlite").expression, schema)
    assert sorted(i.identifier for i in issues) == ["Bar", "Foo"]  # type: ignore[type-var]


def test_unknown_table_does_not_cascade_into_column_errors(schema: SchemaInfo) -> None:
    sql = "SELECT s.title, length FROM Songs s"
    issues = check_schema(parse_sql(sql, "sqlite").expression, schema)
    assert [(i.kind, i.identifier) for i in issues] == [(IssueKind.UNKNOWN_TABLE, "Songs")]


# ---------------------------------------------------------------------------
# validator
# ---------------------------------------------------------------------------


def test_validator_accepts_and_keeps_sql(executor: SafeExecutor, schema: SchemaInfo) -> None:
    result = DefaultValidator(executor).validate("SELECT Name FROM Genre", schema)
    assert result.ok
    assert result.sql == "SELECT Name FROM Genre"
    assert result.issues == []


@pytest.mark.parametrize(
    ("sql", "kind"),
    [
        ("SELEC Name FROM Genre", IssueKind.PARSE),
        ("DELETE FROM Genre", IssueKind.UNSAFE),
        ("SELECT 1; DROP TABLE Genre", IssueKind.PARSE),
        ("WITH d AS (DELETE FROM Genre RETURNING *) SELECT * FROM d", IssueKind.UNSAFE),
        ("SELECT load_extension('x')", IssueKind.UNSAFE),
        ("SELECT Nope FROM Genre", IssueKind.UNKNOWN_COLUMN),
        ("SELECT nosuchfn(Name) FROM Genre", IssueKind.EXPLAIN),
    ],
)
def test_validator_rejections(
    sql: str, kind: IssueKind, executor: SafeExecutor, schema: SchemaInfo
) -> None:
    result = DefaultValidator(executor).validate(sql, schema)
    assert not result.ok
    assert result.issues[0].kind is kind
    assert result.error_message
    assert "\x1b" not in result.error_message


def test_validator_never_runs_unsafe_sql(executor: SafeExecutor, schema: SchemaInfo) -> None:
    before = executor.execute("SELECT COUNT(*) FROM Genre").rows[0][0]
    DefaultValidator(executor).validate("DELETE FROM Genre", schema)
    assert executor.execute("SELECT COUNT(*) FROM Genre").rows[0][0] == before


def test_validator_transpiles_foreign_dialect(executor: SafeExecutor, schema: SchemaInfo) -> None:
    result = DefaultValidator(executor).validate("SELECT TOP 3 Name FROM Genre", schema)
    assert result.ok
    assert result.sql == "SELECT Name FROM Genre LIMIT 3"


def test_validator_repairs_by_regenerating(executor: SafeExecutor, schema: SchemaInfo) -> None:
    # ILIKE parses in sqlglot's SQLite dialect but SQLite itself rejects it.
    result = DefaultValidator(executor).validate(
        "SELECT Name FROM Genre WHERE Name ILIKE '%rock%'", schema
    )
    assert result.ok
    assert result.sql == "SELECT Name FROM Genre WHERE LOWER(Name) LIKE LOWER('%rock%')"
    executor.execute(result.sql)


def test_validator_stages_can_be_disabled(executor: SafeExecutor, schema: SchemaInfo) -> None:
    no_schema = DefaultValidator(executor, check_schema=False)
    result = no_schema.validate("SELECT Nope FROM Genre", schema)
    assert not result.ok  # EXPLAIN still catches it ...
    assert result.issues[0].kind is IssueKind.UNKNOWN_COLUMN  # ... mapped from the DB error
    assert result.issues[0].identifier == "Nope"

    no_explain = DefaultValidator(executor, explain=False)
    assert no_explain.validate("SELECT nosuchfn(Name) FROM Genre", schema).ok

    static_only = DefaultValidator(None, dialect="sqlite")
    assert not static_only.explain
    assert static_only.validate("SELECT Name FROM Genre", schema).ok
    assert not static_only.validate("SELECT Nope FROM Genre", schema).ok


def test_validator_checks_postgres_dialect_statically(schema: SchemaInfo) -> None:
    pg_schema = schema.model_copy(update={"dialect": "postgres"})
    validator = DefaultValidator(None, dialect="postgres")
    assert validator.validate('SELECT "Name" FROM "Genre" WHERE "Name" ILIKE \'%a%\'', pg_schema).ok
    bad = validator.validate("SELECT Nope FROM Genre", pg_schema)
    assert bad.issues[0].kind is IssueKind.UNKNOWN_COLUMN


def test_validator_from_config(executor: SafeExecutor) -> None:
    cfg = SQLSageConfig().with_overrides({"validation.explain": False})
    validator = default_registry().create("validator", "default", cfg, executor=executor)
    assert isinstance(validator, DefaultValidator)
    assert validator.dialect == "sqlite"
    assert validator.explain is False
    assert validator.check_schema is True


@pytest.mark.parametrize(
    ("message", "kind", "identifier"),
    [
        ("no such column: Foo", IssueKind.UNKNOWN_COLUMN, "Foo"),
        ("no such column: t.Foo", IssueKind.UNKNOWN_COLUMN, "t.Foo"),
        ("no such table: Songs", IssueKind.UNKNOWN_TABLE, "Songs"),
        ('column "foo" does not exist', IssueKind.UNKNOWN_COLUMN, "foo"),
        ("column t.foo does not exist LINE 1: ...", IssueKind.UNKNOWN_COLUMN, "t.foo"),
        ('relation "songs" does not exist', IssueKind.UNKNOWN_TABLE, "songs"),
        ("ambiguous column name: Name", IssueKind.AMBIGUOUS_COLUMN, "Name"),
        ('column reference "name" is ambiguous', IssueKind.AMBIGUOUS_COLUMN, "name"),
        ("no such function: foo", IssueKind.EXPLAIN, None),
    ],
)
def test_db_error_mapping(message: str, kind: IssueKind, identifier: str | None) -> None:
    issue = issue_from_db_error(message)
    assert issue.kind is kind
    assert issue.identifier == identifier
    assert issue.message == message

"""Parse candidate SQL, transpiling from another dialect when necessary.

Small models often write the dialect they saw most in training (``SELECT TOP
5`` from T-SQL, backtick identifiers from MySQL) whatever the target is.
:func:`parse_sql` first parses with the target dialect. If that fails, it tries
common source dialects and transpiles the first one that parses into the target,
so the query is repaired without another LLM call.

If the SQL parses in the target dialect, the text is kept exactly as written:
sqlglot's regenerated SQL is used only when the original fails EXPLAIN (see
:mod:`sqlsage.validation.validator`). That way, what we execute and show is
what the model wrote, unless rewriting demonstrably fixes it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

#: Tried in order when the SQL does not parse in the target dialect.
FALLBACK_DIALECTS = ("postgres", "mysql", "tsql", "sqlite", "duckdb", "bigquery")

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def clean_message(message: str) -> str:
    """Strip terminal colour codes and collapse whitespace (sqlglot underlines errors)."""
    return re.sub(r"\s+", " ", _ANSI.sub("", message)).strip()


@dataclass
class ParsedSQL:
    sql: str
    expression: exp.Expression
    #: Source dialect if the SQL had to be transpiled into the target, else ``None``.
    transpiled_from: str | None = None


class SQLParseError(ValueError):
    pass


def _parse_single(sql: str, dialect: str) -> exp.Expression:
    statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    if len(statements) != 1:
        raise SQLParseError(f"expected one statement, found {len(statements)}")
    return statements[0]


def parse_sql(sql: str, dialect: str) -> ParsedSQL:
    """Parse ``sql`` for ``dialect``; raise :class:`SQLParseError` if no dialect can."""
    try:
        return ParsedSQL(sql=sql, expression=_parse_single(sql, dialect))
    except (SqlglotError, SQLParseError) as exc:
        first_error = clean_message(str(exc))

    for source in FALLBACK_DIALECTS:
        if source == dialect:
            continue
        try:
            expression = _parse_single(sql, source)
            transpiled = expression.sql(dialect=dialect)
            return ParsedSQL(
                sql=transpiled,
                expression=_parse_single(transpiled, dialect),
                transpiled_from=source,
            )
        except (SqlglotError, SQLParseError):
            continue
    raise SQLParseError(f"SQL syntax error: {first_error}")


def regenerate(expression: exp.Expression, dialect: str) -> str:
    """sqlglot's rendering of ``expression`` in ``dialect`` (rewrites e.g. ILIKE for SQLite)."""
    return expression.sql(dialect=dialect)

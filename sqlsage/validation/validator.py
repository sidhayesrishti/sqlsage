"""The default :class:`SQLValidator`: parse -> guard -> schema check -> EXPLAIN.

Each stage stops at its first failure, so the model always gets feedback
about the most basic problem first:

1. **parse** with sqlglot; SQL in another dialect is transpiled into the
   target (:mod:`~sqlsage.validation.parser`);
2. **safety**: the same read-only guard the executor applies;
3. **schema**: every table and column must exist
   (:mod:`~sqlsage.validation.schema_check`);
4. **EXPLAIN** dry-run on the read-only connection. It catches what static
   analysis cannot (type errors, unknown functions, dialect quirks) without
   running the query. If EXPLAIN fails and sqlglot's regenerated SQL differs
   from the original (e.g. ``ILIKE`` rewritten for SQLite), the regenerated
   version is tried once before giving up.

Database error messages that name a missing table or column are mapped to
``unknown_table`` / ``unknown_column`` issues, so schema widening works even
for problems only the database noticed.
"""

from __future__ import annotations

import re
from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import QueryExecutionError, QueryTimeoutError, UnsafeQueryError
from sqlsage.core.interfaces import QueryExecutor, SQLValidator
from sqlsage.core.logging import get_logger
from sqlsage.core.types import IssueKind, SchemaInfo, ValidationIssue, ValidationResult
from sqlsage.execution.guard import check_read_only
from sqlsage.validation.parser import SQLParseError, clean_message, parse_sql, regenerate
from sqlsage.validation.schema_check import check_schema

log = get_logger(__name__)

#: (pattern, issue kind) for database errors that name a missing identifier.
_DB_ERROR_PATTERNS: tuple[tuple[re.Pattern[str], IssueKind], ...] = (
    (re.compile(r"no such column:\s*([\w.\"]+)", re.I), IssueKind.UNKNOWN_COLUMN),
    (re.compile(r"no such table:\s*([\w.\"]+)", re.I), IssueKind.UNKNOWN_TABLE),
    (re.compile(r'column "?([\w.]+)"? does not exist', re.I), IssueKind.UNKNOWN_COLUMN),
    (re.compile(r'relation "?([\w.]+)"? does not exist', re.I), IssueKind.UNKNOWN_TABLE),
    (re.compile(r"ambiguous column name:\s*([\w.]+)", re.I), IssueKind.AMBIGUOUS_COLUMN),
    (re.compile(r'column reference "?([\w.]+)"? is ambiguous', re.I), IssueKind.AMBIGUOUS_COLUMN),
)


def issue_from_db_error(message: str) -> ValidationIssue:
    for pattern, kind in _DB_ERROR_PATTERNS:
        match = pattern.search(message)
        if match:
            return ValidationIssue(kind=kind, message=message, identifier=match.group(1).strip('"'))
    return ValidationIssue(kind=IssueKind.EXPLAIN, message=message)


def _same_sql(a: str, b: str) -> bool:
    return " ".join(a.split()).lower() == " ".join(b.split()).lower()


class DefaultValidator(SQLValidator):
    def __init__(
        self,
        executor: QueryExecutor | None = None,
        *,
        dialect: str | None = None,
        check_schema: bool = True,
        explain: bool = True,
    ) -> None:
        self.executor = executor
        self.dialect = dialect or (executor.dialect if executor is not None else None)
        self.check_schema = check_schema
        self.explain = explain and executor is not None

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> DefaultValidator:
        return cls(
            deps.get("executor"),
            dialect=deps.get("dialect"),
            check_schema=config.validation.check_schema,
            explain=config.validation.explain,
        )

    def validate(self, sql: str, schema: SchemaInfo) -> ValidationResult:
        dialect = self.dialect or schema.dialect

        def fail(issue: ValidationIssue, final_sql: str = sql) -> ValidationResult:
            log.debug("validation.failed", kind=issue.kind.value, error=issue.message[:200])
            return ValidationResult(ok=False, sql=final_sql, issues=[issue])

        try:
            parsed = parse_sql(sql, dialect)
        except SQLParseError as exc:
            return fail(ValidationIssue(kind=IssueKind.PARSE, message=str(exc)))
        if parsed.transpiled_from:
            log.info("validation.transpiled", source=parsed.transpiled_from, target=dialect)

        try:
            check_read_only(parsed.sql, dialect)
        except UnsafeQueryError as exc:
            return fail(
                ValidationIssue(kind=IssueKind.UNSAFE, message=clean_message(exc.reason)),
                parsed.sql,
            )

        if self.check_schema:
            issues = check_schema(parsed.expression, schema)
            if issues:
                return ValidationResult(ok=False, sql=parsed.sql, issues=issues)

        if not self.explain:
            return ValidationResult(ok=True, sql=parsed.sql)

        error = self._explain(parsed.sql)
        if error is None:
            return ValidationResult(ok=True, sql=parsed.sql)
        if error.kind is IssueKind.EXPLAIN:
            alternative = regenerate(parsed.expression, dialect)
            if not _same_sql(alternative, parsed.sql) and self._explain(alternative) is None:
                log.info("validation.repaired_by_transpile", dialect=dialect)
                return ValidationResult(ok=True, sql=alternative)
        return fail(error, parsed.sql)

    def _explain(self, sql: str) -> ValidationIssue | None:
        assert self.executor is not None
        try:
            self.executor.explain(sql)
        except QueryTimeoutError as exc:
            return ValidationIssue(kind=IssueKind.TIMEOUT, message=clean_message(str(exc)))
        except UnsafeQueryError as exc:
            return ValidationIssue(kind=IssueKind.UNSAFE, message=clean_message(exc.reason))
        except QueryExecutionError as exc:
            return issue_from_db_error(clean_message(str(exc)))
        return None

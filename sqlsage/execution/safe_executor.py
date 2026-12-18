"""The only component that touches user data — and it can never modify it.

See :mod:`sqlsage.execution.guard` for the three safety layers. The executor
applies all of them on every call, including :meth:`SafeExecutor.explain`:

* the static guard runs first; rejected SQL never reaches a connection;
* the connection and transaction are read-only, and the transaction is always
  rolled back, never committed;
* a statement timeout aborts long queries, and at most ``row_limit`` rows are
  fetched (``row_limit + 1`` are requested to detect truncation). We cap with
  ``fetchmany`` over a streaming cursor instead of rewriting the SQL with a
  ``LIMIT``, so the executed query is exactly the one that was validated and
  shown to the user.
"""

from __future__ import annotations

import base64
import datetime as dt
import decimal
import math
import time
import uuid
from typing import Any

from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import DatabaseConnectionError, QueryExecutionError
from sqlsage.core.interfaces import QueryExecutor
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ExecutionResult
from sqlsage.execution.backends import ReadOnlyBackend, backend_for
from sqlsage.execution.guard import check_read_only

log = get_logger(__name__)


def to_jsonable(value: Any) -> Any:
    """Normalise a DB value to a JSON-friendly primitive.

    Used for both API output and evaluation, so predicted and gold results are
    compared in the same representation.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "base64:" + base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return str(value)


class SafeExecutor(QueryExecutor):
    def __init__(self, db_url: str, *, row_limit: int = 1000, timeout_s: float = 30.0) -> None:
        if row_limit <= 0:
            raise ValueError("row_limit must be positive")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.db_url = db_url
        self.row_limit = row_limit
        self.timeout_s = timeout_s
        self._backend: ReadOnlyBackend = backend_for(db_url)
        self._engine = self._backend.create_engine()

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> SafeExecutor:
        db_url = deps.get("db_url") or config.database.url
        if not db_url:
            raise DatabaseConnectionError("No database URL given (pass one or set database.url)")
        return cls(
            db_url, row_limit=config.execution.row_limit, timeout_s=config.execution.timeout_s
        )

    @property
    def dialect(self) -> str:
        return self._backend.dialect

    @property
    def engine(self) -> Any:
        """The underlying read-only engine (used by schema introspection)."""
        return self._engine

    def execute(self, sql: str, *, row_limit: int | None = None) -> ExecutionResult:
        check_read_only(sql, self.dialect)
        limit = row_limit or self.row_limit
        started = time.perf_counter()
        columns, rows = self._run(sql, fetch=limit + 1, stream=self._backend.stream_results)
        elapsed_ms = (time.perf_counter() - started) * 1000
        truncated = len(rows) > limit
        rows = rows[:limit]
        log.debug(
            "query.executed",
            dialect=self.dialect,
            rows=len(rows),
            truncated=truncated,
            elapsed_ms=round(elapsed_ms, 2),
        )
        return ExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )

    def explain(self, sql: str) -> None:
        check_read_only(sql, self.dialect)
        self._run(self._backend.explain_sql(sql), fetch=None, stream=False, original_sql=sql)

    def close(self) -> None:
        self._engine.dispose()

    def __enter__(self) -> SafeExecutor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals --------------------------------------------------------

    def _run(
        self,
        sql: str,
        *,
        fetch: int | None,
        stream: bool,
        original_sql: str | None = None,
    ) -> tuple[list[str], list[list[Any]]]:
        """Execute inside a guarded read-only transaction that is always rolled back."""
        reported_sql = original_sql or sql
        state = None
        try:
            with self._engine.connect() as conn:
                # no_parameters: pass the SQL to the driver verbatim so '%' in
                # LIKE patterns is not mistaken for a placeholder.
                conn = conn.execution_options(no_parameters=True)
                try:
                    with self._backend.guarded(conn, self.timeout_s) as state:
                        # Streaming applies to the query only, never the
                        # session SET statements issued by the guard.
                        result = conn.exec_driver_sql(
                            sql, execution_options={"stream_results": stream}
                        )
                        columns = list(result.keys()) if result.returns_rows else []
                        if not result.returns_rows:
                            raw_rows: list[Any] = []
                        elif fetch is None:
                            raw_rows = list(result.fetchall())
                        else:
                            raw_rows = list(result.fetchmany(fetch))
                        result.close()
                finally:
                    conn.rollback()
        except DBAPIError as exc:
            timed_out = state.timed_out if state is not None else False
            raise self._backend.translate_error(exc, reported_sql, timed_out=timed_out) from exc
        except SQLAlchemyError as exc:
            raise QueryExecutionError(f"Database error: {exc}", reported_sql) from exc
        rows = [[to_jsonable(v) for v in row] for row in raw_rows]
        return columns, rows

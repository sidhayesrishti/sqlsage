"""Collect distinct values per column for prompts and value matching.

For each column we run one bounded query::

    SELECT col, COUNT(*) FROM t WHERE col IS NOT NULL
    GROUP BY col ORDER BY COUNT(*) DESC, col LIMIT <max_cardinality + 1>

which yields both the frequency ranking (top-k become ``sample_values`` shown
in the prompt) and a cardinality check (if more than ``max_cardinality`` rows
come back the column is an ID / name / free-text column and is skipped).
Low-cardinality columns keep their *complete* value set in ``known_values`` so
a question mentioning "Germany" can be matched even if Germany is not among
the top-k samples.

Columns are skipped, with the reason recorded, when their name looks like PII,
their type is binary, or their values are long free text. All queries run
through the :class:`SafeExecutor`, so sampling is read-only and time-bounded.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from sqlsage.core.config import IndexConfig
from sqlsage.core.errors import QueryExecutionError
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ColumnInfo, SchemaInfo, TableInfo
from sqlsage.execution.safe_executor import SafeExecutor

log = get_logger(__name__)

_BINARY_TYPES = re.compile(r"BLOB|BYTEA|BINARY|IMAGE|GEOMETRY|GEOGRAPHY", re.IGNORECASE)


class PIIDetector:
    def __init__(self, patterns: Sequence[str]) -> None:
        try:
            self._patterns = [re.compile(p, re.IGNORECASE) for p in patterns]
        except re.error as exc:
            raise ValueError(f"Invalid PII pattern: {exc}") from exc

    def is_pii(self, column_name: str) -> bool:
        # Normalise camelCase so r"e_?mail" also catches "EmailAddress".
        normalised = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", column_name).lower()
        return any(p.search(normalised) for p in self._patterns)


class ValueSampler:
    def __init__(
        self,
        executor: SafeExecutor,
        *,
        samples_per_column: int = 5,
        max_cardinality: int = 200,
        max_value_length: int = 60,
        pii_patterns: Sequence[str] = (),
        count_rows: bool = True,
        db_schema: str | None = None,
    ) -> None:
        self.executor = executor
        self.samples_per_column = samples_per_column
        self.max_cardinality = max_cardinality
        self.max_value_length = max_value_length
        self.pii = PIIDetector(pii_patterns)
        self.count_rows = count_rows
        self.db_schema = db_schema
        self._quote = executor.engine.dialect.identifier_preparer.quote

    @classmethod
    def from_index_config(
        cls, executor: SafeExecutor, cfg: IndexConfig, *, db_schema: str | None = None
    ) -> ValueSampler:
        return cls(
            executor,
            samples_per_column=cfg.samples_per_column,
            max_cardinality=cfg.max_sample_cardinality,
            max_value_length=cfg.max_value_length,
            pii_patterns=cfg.pii_patterns,
            count_rows=cfg.count_rows,
            db_schema=db_schema,
        )

    def sample(self, schema: SchemaInfo) -> SchemaInfo:
        """Return a copy of ``schema`` with row counts and column values filled in."""
        started = time.perf_counter()
        out = schema.model_copy(deep=True)
        sampled = 0
        for table in out.tables:
            if self.count_rows:
                table.row_count = self._row_count(table)
            for column in table.columns:
                self._sample_column(table, column)
                sampled += bool(column.known_values)
        log.info(
            "sample.done",
            sampled_columns=sampled,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return out

    # -- internals --------------------------------------------------------

    def _table_ref(self, table: TableInfo) -> str:
        quoted = self._quote(table.name)
        return f"{self._quote(self.db_schema)}.{quoted}" if self.db_schema else quoted

    def _row_count(self, table: TableInfo) -> int | None:
        try:
            result = self.executor.execute(f"SELECT COUNT(*) FROM {self._table_ref(table)}")
        except QueryExecutionError as exc:
            log.warning("sample.count_failed", table=table.name, error=str(exc))
            return None
        value = result.rows[0][0] if result.rows else None
        return int(value) if isinstance(value, (int, float)) else None

    def _skip_reason(self, table: TableInfo, column: ColumnInfo) -> str | None:
        if self.samples_per_column == 0:
            return "disabled"
        if self.pii.is_pii(column.name):
            return "pii"
        if _BINARY_TYPES.search(column.type):
            return "binary"
        if table.row_count == 0:
            return "empty_table"
        return None

    def _sample_column(self, table: TableInfo, column: ColumnInfo) -> None:
        column.sample_values = []
        column.known_values = []
        column.sampling_skipped = self._skip_reason(table, column)
        if column.sampling_skipped:
            return

        col = self._quote(column.name)
        sql = (
            f"SELECT {col}, COUNT(*) AS n FROM {self._table_ref(table)} "
            f"WHERE {col} IS NOT NULL GROUP BY {col} ORDER BY n DESC, {col} "
            f"LIMIT {self.max_cardinality + 1}"
        )
        try:
            result = self.executor.execute(sql, row_limit=self.max_cardinality + 1)
        except QueryExecutionError as exc:
            # e.g. Postgres json columns cannot be grouped.
            log.debug("sample.column_failed", table=table.name, column=column.name, error=str(exc))
            column.sampling_skipped = "error"
            return

        if len(result.rows) > self.max_cardinality:
            column.sampling_skipped = "high_cardinality"
            return
        if not result.rows:
            column.sampling_skipped = "all_null"
            return

        values = [_render(row[0]) for row in result.rows]
        short = [v for v in values if v and len(v) <= self.max_value_length]
        if len(short) < len(values) / 2:
            column.sampling_skipped = "long_text"
            return
        column.known_values = short
        column.sample_values = short[: self.samples_per_column]


def _render(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()

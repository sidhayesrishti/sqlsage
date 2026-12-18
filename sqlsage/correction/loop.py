"""Self-correction: generate -> validate -> execute, feeding errors back to the model.

One *attempt* is a full generate/validate/execute round. An attempt fails at
the first stage that rejects it, and the next attempt's prompt receives every
earlier failure (SQL plus error). At most ``1 + max_retries`` attempts run.

What each failure triggers:

* **no SQL in the reply** -> retry with a reminder of the output format;
* **validation issue** -> retry with the validator's message. If the issue
  names an unknown table or column, the schema subset is first *widened*
  through ``linker.widen`` with those identifiers, because the usual cause is
  that schema linking missed something. The model cannot use a table it was
  never shown;
* **execution error / timeout** -> retry with the database's message (and a
  hint to simplify on timeout);
* **LLM unavailable** (:class:`LLMError`) -> stop immediately. Retrying an
  unreachable server only adds latency, and the HTTP client already retries
  transient failures.

If the model repeats a SQL query that already failed, the feedback says so
explicitly, which helps small models break out of loops. An empty result is a
*successful* attempt: it is flagged to the user, not "corrected" until the
model invents rows.

Every attempt is logged (``correction.attempt``) and returned as an
:class:`~sqlsage.core.types.Attempt`, so the CLI, API and evaluation can
report attempt counts and rescue rates.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import (
    LLMError,
    QueryExecutionError,
    QueryTimeoutError,
    SQLExtractionError,
    UnsafeQueryError,
)
from sqlsage.core.interfaces import QueryExecutor, SchemaLinker, SQLGenerator, SQLValidator
from sqlsage.core.logging import get_logger
from sqlsage.core.types import (
    Attempt,
    CorrectionFeedback,
    ExecutionResult,
    GenerationRequest,
    IssueKind,
    SchemaInfo,
    SchemaSubset,
)
from sqlsage.validation.parser import clean_message
from sqlsage.validation.validator import issue_from_db_error

log = get_logger(__name__)

_WIDEN_KINDS = frozenset({IssueKind.UNKNOWN_TABLE, IssueKind.UNKNOWN_COLUMN})
#: Raw replies quoted back to the model are cut to this many characters.
_MAX_QUOTED_REPLY = 400


@dataclass
class LoopOutcome:
    success: bool
    sql: str | None
    result: ExecutionResult | None
    attempts: list[Attempt]
    subset: SchemaSubset
    error: str | None = None
    #: Summed time per stage across attempts, in milliseconds.
    timings: dict[str, float] = field(default_factory=dict)


class CorrectionLoop:
    def __init__(
        self,
        generator: SQLGenerator,
        validator: SQLValidator,
        executor: QueryExecutor,
        linker: SchemaLinker | None = None,
        *,
        enabled: bool = True,
        max_retries: int = 3,
        widen_on_unknown: bool = True,
        row_limit: int | None = None,
    ) -> None:
        self.generator = generator
        self.validator = validator
        self.executor = executor
        self.linker = linker
        self.enabled = enabled
        self.max_retries = max_retries
        self.widen_on_unknown = widen_on_unknown
        self.row_limit = row_limit

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> CorrectionLoop:
        return cls(
            deps["generator"],
            deps["validator"],
            deps["executor"],
            deps.get("linker"),
            enabled=config.correction.enabled,
            max_retries=config.correction.max_retries,
            widen_on_unknown=config.correction.widen_on_unknown,
            row_limit=config.execution.row_limit,
        )

    @property
    def max_attempts(self) -> int:
        return 1 + (self.max_retries if self.enabled else 0)

    def run(self, request: GenerationRequest, schema: SchemaInfo) -> LoopOutcome:
        subset = request.schema_subset
        feedback: list[CorrectionFeedback] = []
        attempts: list[Attempt] = []
        timings: dict[str, float] = defaultdict(float)
        failed_sql: dict[str, int] = {}  # normalised SQL -> attempt number
        last_sql: str | None = None
        last_error: str | None = None

        def record(attempt: Attempt) -> None:
            attempts.append(attempt)
            log.info(
                "correction.attempt",
                attempt=attempt.number,
                stage=attempt.stage,
                ok=attempt.ok,
                widened=attempt.widened_schema,
                error=(attempt.error or "")[:200] or None,
                ms=attempt.elapsed_ms,
            )

        for number in range(1, self.max_attempts + 1):
            started = time.perf_counter()

            def elapsed(t0: float = started) -> float:
                return round((time.perf_counter() - t0) * 1000, 1)

            # -- generate ---------------------------------------------------------
            t = time.perf_counter()
            current = request.model_copy(update={"schema_subset": subset, "feedback": feedback})
            try:
                generated = self.generator.generate(current)
            except SQLExtractionError as exc:
                timings["generate"] += (time.perf_counter() - t) * 1000
                last_error = str(exc)
                record(Attempt(number=number, sql="", ok=False, stage="generate",
                               error=last_error, elapsed_ms=elapsed()))  # fmt: skip
                feedback = [*feedback, CorrectionFeedback(
                    failed_sql=exc.raw_response[:_MAX_QUOTED_REPLY], error=last_error,
                    stage="generate",
                )]  # fmt: skip
                continue
            except LLMError as exc:
                timings["generate"] += (time.perf_counter() - t) * 1000
                last_error = f"LLM error: {exc}"
                record(Attempt(number=number, sql="", ok=False, stage="generate",
                               error=last_error, elapsed_ms=elapsed()))  # fmt: skip
                break
            timings["generate"] += (time.perf_counter() - t) * 1000
            sql = generated.sql
            last_sql = sql
            repeat_of = failed_sql.get(_norm(sql))

            # -- validate ---------------------------------------------------------
            t = time.perf_counter()
            validation = self.validator.validate(sql, schema)
            timings["validate"] += (time.perf_counter() - t) * 1000
            if not validation.ok:
                last_error = validation.error_message
                widened = False
                missing = [
                    i.identifier
                    for i in validation.issues
                    if i.kind in _WIDEN_KINDS and i.identifier
                ]
                if missing:
                    subset, widened = self._widen(subset, missing, timings)
                record(Attempt(number=number, sql=sql, ok=False, stage="validate",
                               error=last_error, widened_schema=widened,
                               elapsed_ms=elapsed()))  # fmt: skip
                failed_sql.setdefault(_norm(sql), number)
                feedback = [*feedback, CorrectionFeedback(
                    failed_sql=sql, error=_with_repeat_note(last_error, repeat_of),
                    stage="validation",
                )]  # fmt: skip
                continue

            # -- execute ----------------------------------------------------------
            sql = validation.sql
            last_sql = sql
            t = time.perf_counter()
            try:
                result = self.executor.execute(sql, row_limit=self.row_limit)
            except (QueryExecutionError, UnsafeQueryError) as exc:
                timings["execute"] += (time.perf_counter() - t) * 1000
                message = clean_message(getattr(exc, "reason", None) or str(exc))
                if isinstance(exc, QueryTimeoutError):
                    message += " The query took too long: write a simpler or more selective query."
                last_error = message
                widened = False
                issue = issue_from_db_error(message)
                if issue.kind in _WIDEN_KINDS and issue.identifier:
                    subset, widened = self._widen(subset, [issue.identifier], timings)
                record(Attempt(number=number, sql=sql, ok=False, stage="execute",
                               error=message, widened_schema=widened,
                               elapsed_ms=elapsed()))  # fmt: skip
                failed_sql.setdefault(_norm(sql), number)
                feedback = [*feedback, CorrectionFeedback(
                    failed_sql=sql, error=_with_repeat_note(message, repeat_of),
                    stage="execution",
                )]  # fmt: skip
                continue
            timings["execute"] += (time.perf_counter() - t) * 1000

            record(Attempt(number=number, sql=sql, ok=True, stage="done", elapsed_ms=elapsed()))
            return LoopOutcome(
                success=True,
                sql=sql,
                result=result,
                attempts=attempts,
                subset=subset,
                timings=_rounded(timings),
            )

        return LoopOutcome(
            success=False,
            sql=last_sql,
            result=None,
            attempts=attempts,
            subset=subset,
            error=last_error,
            timings=_rounded(timings),
        )

    def _widen(
        self, subset: SchemaSubset, missing: list[str], timings: dict[str, float]
    ) -> tuple[SchemaSubset, bool]:
        if not (self.enabled and self.widen_on_unknown and self.linker) or subset.is_full_schema:
            return subset, False
        t = time.perf_counter()
        widened = self.linker.widen(subset, missing)
        timings["widen"] += (time.perf_counter() - t) * 1000
        return widened, widened.ddl != subset.ddl


def _norm(sql: str) -> str:
    return " ".join(sql.split()).lower().rstrip(";")


def _with_repeat_note(error: str, repeat_of: int | None) -> str:
    if repeat_of is None:
        return error
    return (
        f"{error} (This is the same query as attempt {repeat_of}, which already failed: change it.)"
    )


def _rounded(timings: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in timings.items()}

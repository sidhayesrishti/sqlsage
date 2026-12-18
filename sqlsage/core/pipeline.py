"""The microkernel: wires registered components into the question -> answer pipeline.

::

    question --> linker.link --> examples.search --> CorrectionLoop ------------> QueryResult
                 (schema subset)  (few-shot)         generate -> validate -> execute  + explanation
                                                          ^            |
                                                          +-- widen <--+ (unknown names)

The pipeline only knows the abstract interfaces. Every component comes from
the registry under the name configured in ``components`` / ``llm.provider``
/ ``retrieval.strategy``, or is injected directly (tests, evaluation,
ablations). Each stage is timed into ``QueryResult.stage_latency_ms``.

Conversation memory: pass a :class:`~sqlsage.memory.ConversationMemory` to
:meth:`Pipeline.query`. A follow-up is first rewritten into a standalone question
(``rewrite`` stage), the earlier turns go into the prompt, and the new turn is
recorded afterwards.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import SQLSageError
from sqlsage.core.interfaces import (
    LLMClient,
    QueryExecutor,
    SchemaIndexer,
    SchemaLinker,
    SQLGenerator,
    SQLValidator,
)
from sqlsage.core.logging import get_logger
from sqlsage.core.registry import Registry, default_registry
from sqlsage.core.types import (
    ConversationTurn,
    GenerationRequest,
    IndexStatus,
    QueryResult,
    SchemaInfo,
)
from sqlsage.correction.loop import CorrectionLoop
from sqlsage.generation.examples import ExampleStore
from sqlsage.generation.explainer import ResultExplainer
from sqlsage.memory import ConversationMemory, QuestionRewriter

log = get_logger(__name__)


class Pipeline:
    def __init__(
        self,
        *,
        config: SQLSageConfig,
        executor: QueryExecutor,
        linker: SchemaLinker,
        generator: SQLGenerator,
        validator: SQLValidator,
        examples: ExampleStore | None = None,
        explainer: ResultExplainer | None = None,
        indexer: SchemaIndexer | None = None,
        index_status: IndexStatus | None = None,
        llm: LLMClient | None = None,
        db_id: str | None = None,
    ) -> None:
        self.config = config
        self.executor = executor
        self.linker = linker
        self.generator = generator
        self.validator = validator
        self.examples = examples
        self.explainer = explainer or ResultExplainer(None)
        self.rewriter = QuestionRewriter(llm)
        self.indexer = indexer
        self.index_status = index_status
        self.llm = llm
        self.db_id = db_id
        self.loop = CorrectionLoop.from_config(
            config, generator=generator, validator=validator, executor=executor, linker=linker
        )
        # The validator checks against the whole schema, not the linked subset.
        full = linker.full_schema()
        self.schema = SchemaInfo(dialect=executor.dialect, tables=full.tables)

    @classmethod
    def from_config(
        cls,
        config: SQLSageConfig,
        db_url: str | None = None,
        *,
        llm: LLMClient | None = None,
        embedder: Any = None,
        examples: ExampleStore | None = None,
        registry: Registry | None = None,
        auto_index: bool = True,
        db_id: str | None = None,
    ) -> Pipeline:
        """Build every component from config.

        With ``auto_index`` the database is indexed first if needed. The
        indexer's fingerprint makes that a cheap no-op when the index is fresh,
        and a rebuild when the schema changed.
        """
        db_url = db_url or config.database.url
        if not db_url:
            raise SQLSageError("No database URL given (pass one or set database.url)")
        reg = registry or default_registry()
        comps = config.components

        executor: QueryExecutor = reg.create(  # type: ignore[assignment]
            "executor", comps.executor, config, db_url=db_url
        )
        try:
            if llm is None:
                llm = reg.create("llm", config.llm.provider, config)  # type: ignore[assignment]
            indexer: SchemaIndexer = reg.create(  # type: ignore[assignment]
                "indexer",
                comps.indexer,
                config,
                db_url=db_url,
                executor=executor,
                embedder=embedder,
                llm=llm,
            )
            status = indexer.index() if auto_index else indexer.status()
            linker: SchemaLinker = reg.create(  # type: ignore[assignment]
                "linker", comps.linker, config, indexer=indexer, db_url=db_url, embedder=embedder
            )
            generator: SQLGenerator = reg.create(  # type: ignore[assignment]
                "generator", comps.generator, config, llm=llm
            )
            validator: SQLValidator = reg.create(  # type: ignore[assignment]
                "validator", comps.validator, config, executor=executor
            )
        except Exception:
            executor.close()
            raise
        if examples is None:
            examples = ExampleStore.from_config(config.generation)
        explainer = ResultExplainer(llm if config.generation.explain_results else None)
        return cls(
            config=config,
            executor=executor,
            linker=linker,
            generator=generator,
            validator=validator,
            examples=examples,
            explainer=explainer,
            indexer=indexer,
            index_status=status,
            llm=llm,
            db_id=db_id,
        )

    # -- querying -------------------------------------------------------------

    def query(
        self,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
        standalone_question: str | None = None,
        memory: ConversationMemory | None = None,
    ) -> QueryResult:
        """Answer ``question``.

        ``memory`` (a conversation) supplies the history, triggers follow-up
        rewriting and records the new turn. Alternatively pass ``history`` and an
        already rewritten ``standalone_question`` directly.
        """
        question = question.strip()
        if not question:
            raise SQLSageError("Empty question")
        started = time.perf_counter()
        timings: dict[str, float] = {}
        use_memory = self.config.memory.enabled
        if memory is not None and use_memory:
            history = memory.turns
        if standalone_question is None and use_memory and history:
            t = time.perf_counter()
            standalone_question = self.rewriter.rewrite(question, history)
            timings["rewrite"] = _ms(t)
        standalone = (standalone_question or question).strip()
        result = self._answer(question, standalone, history, started, timings)
        if memory is not None and use_memory:
            memory.add(
                ConversationTurn(
                    question=question,
                    standalone_question=standalone,
                    sql=result.sql if result.success else None,
                )
            )
        return result

    def _answer(
        self,
        question: str,
        standalone: str,
        history: Sequence[ConversationTurn],
        started: float,
        timings: dict[str, float],
    ) -> QueryResult:

        t = time.perf_counter()
        subset = self.linker.link(standalone)
        timings["link"] = _ms(t)

        examples = []
        if self.examples is not None and self.config.generation.few_shot:
            t = time.perf_counter()
            examples = self.examples.search(
                standalone,
                self.config.generation.few_shot_k,
                dialect=self.executor.dialect,
                db_id=self.db_id,
            )
            timings["examples"] = _ms(t)

        max_turns = self.config.memory.max_turns if self.config.memory.enabled else 0
        request = GenerationRequest(
            question=standalone,
            dialect=self.executor.dialect,
            schema_subset=subset,
            examples=examples,
            history=list(history)[-max_turns:] if max_turns else [],
        )
        outcome = self.loop.run(request, self.schema)
        timings.update(outcome.timings)

        if not outcome.success or outcome.result is None:
            timings["total"] = _ms(started)
            n = len(outcome.attempts)
            result = QueryResult(
                question=question,
                standalone_question=standalone,
                success=False,
                sql=outcome.sql,
                error=(
                    f"Could not produce a working query after {n} attempt"
                    f"{'s' if n != 1 else ''}: {outcome.error}"
                ),
                attempts=outcome.attempts,
                schema_tables=subset.table_names,
                schema_tokens=subset.token_estimate,
                widened_tables=_added(subset.table_names, outcome.subset.table_names),
                stage_latency_ms=timings,
            )
            log.info("query.failed", attempts=n, ms=timings["total"])
            return result

        rows = outcome.result
        t = time.perf_counter()
        explanation = self.explainer.explain(standalone, outcome.sql or "", rows)
        timings["explain"] = _ms(t)
        timings["total"] = _ms(started)
        log.info(
            "query.done",
            attempts=len(outcome.attempts),
            rows=rows.row_count,
            empty=rows.row_count == 0,
            ms=timings["total"],
        )
        return QueryResult(
            question=question,
            standalone_question=standalone,
            success=True,
            sql=outcome.sql,
            columns=rows.columns,
            rows=rows.rows,
            row_count=rows.row_count,
            truncated=rows.truncated,
            empty=rows.row_count == 0,
            explanation=explanation,
            attempts=outcome.attempts,
            schema_tables=subset.table_names,
            schema_tokens=subset.token_estimate,
            widened_tables=_added(subset.table_names, outcome.subset.table_names),
            stage_latency_ms=timings,
        )

    def close(self) -> None:
        close_llm = getattr(self.llm, "close", None)
        if callable(close_llm):
            close_llm()
        self.executor.close()

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _added(before: Sequence[str], after: Sequence[str]) -> list[str]:
    return [t for t in after if t not in set(before)]


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)

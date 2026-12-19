"""Run evaluations and ablations.

Every *ablation* is a named set of config overrides applied on top of the
user's config, so an ablation changes exactly one thing relative to ``full``:

=====================  =========================================================
``full``               the configured system (hybrid retrieval, self-correction,
                       few-shot, value matching)
``full_schema``        no retrieval: the whole schema in the prompt
``dense`` / ``bm25``   a single retriever instead of hybrid fusion
``no_value_matching``  hybrid retrieval without the value-match list
``no_correction``      one attempt, no retries or widening
``no_few_shot``        no retrieved examples in the prompt
=====================  =========================================================

All runs use these settings, whatever the config says:

* ``generation.explain_results = false``: explanations do not affect EX and
  would double LLM calls;
* ``memory.enabled = false``: benchmark questions are independent;
* ``execution.row_limit = 100000``, so row-cap truncation cannot decide a
  comparison. A gold result that still hits the cap is excluded as unscorable.

``--linking-only`` runs just schema linking (no LLM, no SQL execution) and
reports recall, coverage, subset size and latency. It is the fast way to
compare retrieval strategies, and it needs no model server.

Gold SQL is executed through the same read-only executor. A gold query that
fails (some benchmark gold queries do) is recorded as ``gold_error`` and left
out of EX instead of counting as a model failure.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import ConfigError, LLMError, SQLSageError
from sqlsage.core.interfaces import LLMClient, SchemaLinker
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ChatMessage, QueryResult, SchemaInfo
from sqlsage.evaluation.datasets import EvalExample
from sqlsage.evaluation.metrics import (
    linking_precision,
    linking_recall,
    query_is_ordered,
    referenced_tables,
    results_match,
)
from sqlsage.evaluation.report import AblationResult, EvalReport, compute_metrics

log = get_logger(__name__)

ABLATIONS: dict[str, dict[str, Any]] = {
    "full": {},
    "full_schema": {"retrieval.strategy": "full"},
    "dense": {"retrieval.strategy": "dense"},
    "bm25": {"retrieval.strategy": "bm25"},
    "no_value_matching": {"retrieval.value_matching": False},
    "no_correction": {"correction.enabled": False},
    "no_few_shot": {"generation.few_shot": False},
}

EVAL_OVERRIDES: dict[str, Any] = {
    "generation.explain_results": False,
    "memory.enabled": False,
    "execution.row_limit": 100_000,
}

ProgressCallback = Callable[[str, int, int], None]


class ExampleRecord(BaseModel):
    id: str
    db_id: str
    question: str
    gold_sql: str
    difficulty: str | None = None
    pred_sql: str | None = None
    #: The pipeline produced SQL that executed (valid SQL).
    success: bool = False
    #: Execution match with gold; ``None`` when not scorable (gold failed / linking-only).
    exec_match: bool | None = None
    first_attempt_ok: bool = False
    attempts: int = 0
    gold_tables: list[str] = Field(default_factory=list)
    linked_tables: list[str] = Field(default_factory=list)
    widened_tables: list[str] = Field(default_factory=list)
    linking_recall: float = 0.0
    linking_precision: float = 0.0
    schema_tokens: int = 0
    latency_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    gold_error: str | None = None


def linking_ablations(names: Iterable[str]) -> list[str]:
    """Ablations that change schema linking (the rest are identical in linking-only mode)."""
    return [n for n in names if all(k.startswith("retrieval.") for k in ABLATIONS.get(n, {"x": 0}))]


def check_llm(llm: LLMClient) -> None:
    """Fail fast with a helpful message if the model server is unreachable."""
    try:
        llm.complete([ChatMessage(role="user", content="Reply with OK.")], max_tokens=4)
    except LLMError as exc:
        raise SQLSageError(
            f"The LLM is not reachable ({exc}). Start it (e.g. `ollama serve` and "
            f"`ollama pull {llm.model_name}`) or use --linking-only to evaluate retrieval only."
        ) from exc


def select_examples(
    examples: Sequence[EvalExample], *, limit: int | None, seed: int | None
) -> list[EvalExample]:
    chosen = list(examples)
    if seed is not None:
        random.Random(seed).shuffle(chosen)
    if limit is not None:
        chosen = chosen[:limit]
    return chosen


def _group_by_db(examples: Sequence[EvalExample]) -> dict[str, list[EvalExample]]:
    groups: dict[str, list[EvalExample]] = {}
    for example in examples:
        groups.setdefault(example.db_url, []).append(example)
    return groups


class Evaluator:
    def __init__(
        self,
        config: SQLSageConfig,
        *,
        llm: LLMClient | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.progress = progress

    def config_for(self, ablation: str) -> SQLSageConfig:
        if ablation not in ABLATIONS:
            raise ConfigError(f"Unknown ablation {ablation!r}; choose from {', '.join(ABLATIONS)}")
        return self.config.with_overrides({**EVAL_OVERRIDES, **ABLATIONS[ablation]})

    # -- full pipeline ------------------------------------------------------------

    def run(self, ablation: str, examples: Sequence[EvalExample]) -> AblationResult:
        from sqlsage.core.pipeline import Pipeline
        from sqlsage.core.registry import default_registry

        config = self.config_for(ablation)
        if self.llm is None:
            self.llm = default_registry().create("llm", config.llm.provider, config)  # type: ignore[assignment]
            check_llm(self.llm)  # type: ignore[arg-type]
        records: list[ExampleRecord] = []
        started = time.perf_counter()
        for db_url, group in _group_by_db(examples).items():
            with Pipeline.from_config(config, db_url, llm=self.llm, db_id=group[0].db_id) as pipe:
                gold_cache: dict[str, Any] = {}
                for example in group:
                    records.append(self._run_one(pipe, example, gold_cache))
                    self._tick(ablation, len(records), len(examples))
        return AblationResult(
            name=ablation,
            overrides=ABLATIONS[ablation],
            records=records,
            metrics=compute_metrics(records),
            elapsed_s=round(time.perf_counter() - started, 1),
        )

    def _run_one(
        self, pipe: Any, example: EvalExample, gold_cache: dict[str, Any]
    ) -> ExampleRecord:
        schema: SchemaInfo = pipe.schema
        record = ExampleRecord(
            id=example.id,
            db_id=example.db_id,
            question=example.question,
            gold_sql=example.gold_sql,
            difficulty=example.difficulty,
            gold_tables=sorted(referenced_tables(example.gold_sql, schema.dialect, schema)),
        )
        try:
            result: QueryResult = pipe.query(example.question)
        except SQLSageError as exc:
            record.error = str(exc)
            return record
        record.pred_sql = result.sql
        record.success = result.success
        record.error = result.error
        record.attempts = len(result.attempts)
        record.first_attempt_ok = bool(result.attempts and result.attempts[0].ok)
        record.linked_tables = result.schema_tables
        record.widened_tables = result.widened_tables
        record.linking_recall = linking_recall(record.gold_tables, result.schema_tables)
        record.linking_precision = linking_precision(record.gold_tables, result.schema_tables)
        record.schema_tokens = result.schema_tokens
        record.latency_ms = result.stage_latency_ms

        gold = gold_cache.get(example.gold_sql)
        if gold is None:
            try:
                gold = pipe.executor.execute(example.gold_sql)
            except SQLSageError as exc:
                gold = exc
            gold_cache[example.gold_sql] = gold
        if isinstance(gold, Exception):
            record.gold_error = str(gold)
            return record
        if gold.truncated:
            record.gold_error = "gold result exceeds the evaluation row limit"
            return record
        if result.success:
            record.exec_match = results_match(
                result.rows, gold.rows, ordered=query_is_ordered(example.gold_sql, schema.dialect)
            )
        else:
            record.exec_match = False
        return record

    # -- linking only ---------------------------------------------------------------

    def run_linking(self, ablation: str, examples: Sequence[EvalExample]) -> AblationResult:
        from sqlsage.core.registry import default_registry
        from sqlsage.index.indexer import DefaultIndexer

        config = self.config_for(ablation)
        registry = default_registry()
        records: list[ExampleRecord] = []
        started = time.perf_counter()
        for db_url, group in _group_by_db(examples).items():
            with DefaultIndexer(db_url, config) as indexer:
                indexer.index()
                linker: SchemaLinker = registry.create(  # type: ignore[assignment]
                    "linker", config.components.linker, config, indexer=indexer
                )
                full = linker.full_schema()
                schema = SchemaInfo(dialect=indexer.executor.dialect, tables=full.tables)
            for example in group:
                gold_tables = sorted(referenced_tables(example.gold_sql, schema.dialect, schema))
                t = time.perf_counter()
                subset = linker.link(example.question)
                ms = round((time.perf_counter() - t) * 1000, 1)
                records.append(
                    ExampleRecord(
                        id=example.id,
                        db_id=example.db_id,
                        question=example.question,
                        gold_sql=example.gold_sql,
                        difficulty=example.difficulty,
                        gold_tables=gold_tables,
                        linked_tables=subset.table_names,
                        linking_recall=linking_recall(gold_tables, subset.table_names),
                        linking_precision=linking_precision(gold_tables, subset.table_names),
                        schema_tokens=subset.token_estimate,
                        latency_ms={"link": ms, "total": ms},
                    )
                )
                self._tick(ablation, len(records), len(examples))
        return AblationResult(
            name=ablation,
            overrides=ABLATIONS[ablation],
            records=records,
            metrics=compute_metrics(records, linking_only=True),
            elapsed_s=round(time.perf_counter() - started, 1),
        )

    def _tick(self, ablation: str, done: int, total: int) -> None:
        if self.progress is not None:
            self.progress(ablation, done, total)


def run_evaluation(
    config: SQLSageConfig,
    examples: Sequence[EvalExample],
    *,
    ablations: Sequence[str] = ("full",),
    limit: int | None = None,
    seed: int | None = None,
    linking_only: bool = False,
    output_dir: str | Path = "eval_results",
    dataset_name: str = "dataset",
    llm: LLMClient | None = None,
    progress: ProgressCallback | None = None,
) -> EvalReport:
    """Run each ablation over the same examples and write ``report.json`` / ``report.md``."""
    unknown = [a for a in ablations if a not in ABLATIONS]
    if unknown:
        raise ConfigError(f"Unknown ablation(s) {unknown}; choose from {', '.join(ABLATIONS)}")
    chosen = select_examples(examples, limit=limit, seed=seed)
    if not chosen:
        raise ConfigError("No examples to evaluate")
    names = list(dict.fromkeys(ablations))
    skipped: list[str] = []
    if linking_only:
        keep = linking_ablations(names)
        skipped = [n for n in names if n not in keep]
        names = keep
        if not names:
            raise ConfigError(
                "None of the requested ablations change schema linking; with --linking-only use "
                f"{', '.join(linking_ablations(ABLATIONS))}"
            )

    evaluator = Evaluator(config, llm=llm, progress=progress)
    results = [
        evaluator.run_linking(n, chosen) if linking_only else evaluator.run(n, chosen)
        for n in names
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = Path(output_dir) / f"{dataset_name.replace(':', '-')}-{stamp}"
    report = EvalReport(
        dataset=dataset_name,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        mode="linking" if linking_only else "end-to-end",
        llm_model=None if linking_only else config.llm.model,
        embedding_model=(
            config.embedding.provider
            if config.embedding.provider == "hashing"
            else config.embedding.model
        ),
        n_examples=len(chosen),
        n_databases=len({e.db_url for e in chosen}),
        skipped_ablations=skipped,
        ablations=results,
        output_dir=str(out),
    )
    report.write(out)
    log.info("eval.done", dir=str(out), ablations=names)
    return report


def load_records(path: str | Path) -> list[ExampleRecord]:
    """Read per-example records back from a ``records-<ablation>.jsonl`` file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ExampleRecord.model_validate(json.loads(line)) for line in lines if line.strip()]

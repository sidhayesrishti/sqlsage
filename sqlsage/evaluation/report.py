"""Aggregate metrics and JSON / markdown reports.

Output directory layout::

    <output>/<dataset>-<timestamp>/
        report.json               summary, metrics per ablation, run settings
        report.md                 the same as readable tables, plus sample failures
        records-<ablation>.jsonl  one line per example (for error analysis)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from sqlsage.evaluation.metrics import percentile

if TYPE_CHECKING:
    from sqlsage.evaluation.runner import ExampleRecord

#: Latency stages reported (when present), in pipeline order.
STAGES = ("rewrite", "link", "examples", "generate", "validate", "widen", "execute", "total")
MAX_FAILURES_SHOWN = 10


def _rate(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def compute_metrics(
    records: Sequence[ExampleRecord], *, linking_only: bool = False
) -> dict[str, Any]:
    n = len(records)
    metrics: dict[str, Any] = {"examples": n}
    if not n:
        return metrics

    recalls = [r.linking_recall for r in records]
    metrics["linking_recall"] = round(mean(recalls), 4)
    metrics["linking_coverage"] = _rate([r == 1.0 for r in recalls])
    metrics["linking_precision"] = round(mean(r.linking_precision for r in records), 4)
    metrics["avg_linked_tables"] = round(mean(len(r.linked_tables) for r in records), 2)
    metrics["avg_schema_tokens"] = round(mean(r.schema_tokens for r in records), 1)

    if not linking_only:
        scored = [r for r in records if r.exec_match is not None]
        metrics["scored"] = len(scored)
        metrics["gold_errors"] = sum(r.gold_error is not None for r in records)
        metrics["execution_accuracy"] = _rate([bool(r.exec_match) for r in scored])
        metrics["valid_sql_rate"] = _rate([r.success for r in records])
        metrics["first_attempt_valid_rate"] = _rate([r.first_attempt_ok for r in records])
        retried = [r for r in records if r.attempts > 0 and not r.first_attempt_ok]
        metrics["needed_correction"] = len(retried)
        metrics["rescue_rate"] = _rate([r.success for r in retried])
        metrics["rescued_correct_rate"] = _rate(
            [bool(r.exec_match) for r in retried if r.exec_match is not None]
        )
        metrics["avg_attempts"] = round(mean(r.attempts for r in records), 2)
        by_difficulty: dict[str, list[bool]] = {}
        for r in scored:
            if r.difficulty:
                by_difficulty.setdefault(r.difficulty, []).append(bool(r.exec_match))
        if by_difficulty:
            metrics["execution_accuracy_by_difficulty"] = {
                k: {"n": len(v), "ex": _rate(v)} for k, v in sorted(by_difficulty.items())
            }

    latency: dict[str, dict[str, float]] = {}
    for stage in STAGES:
        values = [r.latency_ms[stage] for r in records if stage in r.latency_ms]
        if values:
            latency[stage] = {
                "mean": round(mean(values), 1),
                "p50": round(percentile(values, 0.5), 1),
                "p95": round(percentile(values, 0.95), 1),
            }
    metrics["latency_ms"] = latency
    return metrics


class AblationResult(BaseModel):
    name: str
    overrides: dict[str, Any]
    records: list[Any] = Field(default_factory=list, exclude=True)
    metrics: dict[str, Any]
    elapsed_s: float = 0.0


class EvalReport(BaseModel):
    dataset: str
    created_at: str
    mode: str  # "end-to-end" | "linking"
    llm_model: str | None
    embedding_model: str
    n_examples: int
    n_databases: int
    skipped_ablations: list[str] = Field(default_factory=list)
    ablations: list[AblationResult]
    output_dir: str

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "report.json").write_text(self.model_dump_json(indent=2), encoding="utf-8")
        (directory / "report.md").write_text(self.markdown(), encoding="utf-8")
        for ablation in self.ablations:
            lines = (json.dumps(r.model_dump(mode="json")) for r in ablation.records)
            (directory / f"records-{ablation.name}.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    # -- markdown ---------------------------------------------------------------

    def markdown_summary(self) -> str:
        """The headline comparison table (also printed by the CLI)."""
        if self.mode == "linking":
            columns = [
                "recall", "coverage", "precision", "avg tables", "avg tokens", "link p50 ms",
            ]  # fmt: skip

            def cells(m: dict[str, Any]) -> list[str]:
                return [
                    _pct(m.get("linking_recall")),
                    _pct(m.get("linking_coverage")),
                    _pct(m.get("linking_precision")),
                    str(m.get("avg_linked_tables", "")),
                    str(m.get("avg_schema_tokens", "")),
                    _lat(m, "link", "p50"),
                ]
        else:
            columns = [
                "EX", "valid SQL", "1st-try valid", "rescue", "linking recall",
                "avg tokens", "avg attempts", "p50 total ms",
            ]  # fmt: skip

            def cells(m: dict[str, Any]) -> list[str]:
                return [
                    _pct(m.get("execution_accuracy")),
                    _pct(m.get("valid_sql_rate")),
                    _pct(m.get("first_attempt_valid_rate")),
                    _pct(m.get("rescue_rate")),
                    _pct(m.get("linking_recall")),
                    str(m.get("avg_schema_tokens", "")),
                    str(m.get("avg_attempts", "")),
                    _lat(m, "total", "p50"),
                ]

        lines = [
            "| ablation | " + " | ".join(columns) + " |",
            "|---|" + "---:|" * len(columns),
        ]
        lines += [f"| {a.name} | " + " | ".join(cells(a.metrics)) + " |" for a in self.ablations]
        return "\n".join(lines)

    def markdown(self) -> str:
        lines = [
            f"# SQLSage evaluation: {self.dataset}",
            "",
            f"- Mode: **{self.mode}**",
            f"- Examples: {self.n_examples} across {self.n_databases} database(s)",
            f"- LLM: {self.llm_model or 'n/a (linking only)'}",
            f"- Embeddings: {self.embedding_model}",
            f"- Run at: {self.created_at}",
        ]
        if self.skipped_ablations:
            lines.append(f"- Skipped (no effect on linking): {', '.join(self.skipped_ablations)}")
        lines += ["", "## Summary", "", self.markdown_summary(), ""]

        lines += ["## Latency per stage (ms: mean / p50 / p95)", ""]
        stages = [
            s for s in STAGES if any(s in a.metrics.get("latency_ms", {}) for a in self.ablations)
        ]
        lines.append("| ablation | " + " | ".join(stages) + " |")
        lines.append("|---|" + "---:|" * len(stages))
        for a in self.ablations:
            cells = []
            for stage in stages:
                lat = a.metrics.get("latency_ms", {}).get(stage)
                cells.append(
                    f"{lat['mean']:.0f} / {lat['p50']:.0f} / {lat['p95']:.0f}" if lat else ""
                )
            lines.append(f"| {a.name} | " + " | ".join(cells) + " |")
        lines.append("")

        for a in self.ablations:
            by_diff = a.metrics.get("execution_accuracy_by_difficulty")
            if by_diff:
                lines += [f"## Execution accuracy by difficulty: {a.name}", ""]
                lines += ["| difficulty | n | EX |", "|---|---:|---:|"]
                lines += [f"| {k} | {v['n']} | {_pct(v['ex'])} |" for k, v in by_diff.items()]
                lines.append("")

        lines += ["## Metric definitions", "", *METRIC_NOTES, ""]

        for a in self.ablations:
            failures = [r for r in a.records if self._failed(r)][:MAX_FAILURES_SHOWN]
            if not failures:
                continue
            lines += [f"## Sample failures: {a.name}", ""]
            for r in failures:
                lines.append(f"- **{r.id}** ({r.db_id}): {r.question}")
                if self.mode == "linking":
                    missing = sorted(set(r.gold_tables) - set(r.linked_tables))
                    lines.append(f"  - missing tables: {', '.join(missing)}")
                else:
                    lines.append(f"  - gold: `{_one_line(r.gold_sql)}`")
                    lines.append(f"  - pred: `{_one_line(r.pred_sql or '-')}`")
                    if r.error:
                        lines.append(f"  - error: {_one_line(r.error)[:300]}")
            lines.append("")
        return "\n".join(lines)

    def _failed(self, record: ExampleRecord) -> bool:
        if self.mode == "linking":
            return record.linking_recall < 1.0
        return record.exec_match is False


METRIC_NOTES = [
    "- **EX**: execution accuracy. Predicted and gold results are equal as row multisets "
    "(ordered when the gold query has ORDER BY), up to column order.",
    "- **valid SQL**: the pipeline produced SQL that executed successfully.",
    "- **1st-try valid**: valid without any self-correction.",
    "- **rescue**: among questions whose first attempt failed, the share that ended with "
    "valid SQL.",
    "- **linking recall**: share of gold-SQL tables present in the linked schema (before "
    "widening); **coverage**: share of questions with recall 1.0; **precision**: share of "
    "linked tables the gold SQL uses.",
    "- **avg tokens**: estimated prompt tokens of the schema subset.",
]


def _pct(value: Any) -> str:
    return "" if value is None else f"{100 * value:.1f}%"


def _lat(metrics: dict[str, Any], stage: str, key: str) -> str:
    value = metrics.get("latency_ms", {}).get(stage, {}).get(key)
    return "" if value is None else f"{value:.0f}"


def _one_line(text: str) -> str:
    return " ".join(text.split()).replace("`", "'")

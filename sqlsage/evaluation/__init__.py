"""Evaluation harness: Spider / BIRD / custom loaders, metrics, ablations, reports."""

from sqlsage.evaluation.datasets import (
    EvalExample,
    load_bird,
    load_custom,
    load_dataset,
    load_spider,
)
from sqlsage.evaluation.metrics import (
    linking_precision,
    linking_recall,
    query_is_ordered,
    referenced_tables,
    results_match,
)
from sqlsage.evaluation.report import AblationResult, EvalReport, compute_metrics
from sqlsage.evaluation.runner import ABLATIONS, Evaluator, ExampleRecord, run_evaluation

__all__ = [
    "ABLATIONS",
    "AblationResult",
    "EvalExample",
    "EvalReport",
    "Evaluator",
    "ExampleRecord",
    "compute_metrics",
    "linking_precision",
    "linking_recall",
    "load_bird",
    "load_custom",
    "load_dataset",
    "load_spider",
    "query_is_ordered",
    "referenced_tables",
    "results_match",
    "run_evaluation",
]

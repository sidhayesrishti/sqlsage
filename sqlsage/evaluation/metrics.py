"""Evaluation metrics.

**Execution accuracy (EX).** Predicted and gold queries are both executed. They
match if they return the same rows:

* as a *multiset* (order ignored) unless the gold query has a top-level
  ``ORDER BY``, in which case row order must match too;
* up to a *permutation of columns*. ``SELECT name, count`` and ``SELECT count,
  name`` answer the same question, as in Spider's official test-suite
  evaluation. Candidate permutations are pruned by comparing each column's value
  multiset, so this stays cheap;
* with values normalised: ``1 == 1.0 == True``, floats compared to 6 decimal places.

**Schema linking recall / precision.** Recall is the fraction of tables
referenced by the gold SQL (CTE names excluded) that the linker put in the
schema subset; "coverage" is the share of questions with recall 1.0, i.e. every
needed table was shown. Precision is the fraction of shown tables the gold SQL
actually uses, so it penalises padding the prompt with irrelevant tables.
These are *set* metrics, not ranking metrics (MRR, NDCG): the generator sees
the subset as a whole, so the order inside it is not something it experiences.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sqlsage.core.types import SchemaInfo

#: Upper bound on column permutations tried before giving up on a match.
MAX_PERMUTATIONS = 5000


def normalize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        if value.is_integer():
            return int(value)
        return round(value, 6)
    return value


def _rows(rows: Iterable[Sequence[Any]]) -> list[tuple[Any, ...]]:
    return [tuple(normalize_value(v) for v in row) for row in rows]


def _key(value: Any) -> tuple[str, str]:
    return (type(value).__name__, repr(value))


def results_match(
    pred_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    *,
    ordered: bool = False,
) -> bool:
    pred, gold = _rows(pred_rows), _rows(gold_rows)
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(r) != width for r in pred):
        return False

    def same(candidate: list[tuple[Any, ...]]) -> bool:
        if ordered:
            return candidate == gold
        return Counter(map(_counter_key, candidate)) == Counter(map(_counter_key, gold))

    if same(pred):
        return True
    if width == 1:
        return False

    # Column permutation: gold column i may come from any predicted column whose
    # value multiset is identical.
    gold_cols = [Counter(_key(r[i]) for r in gold) for i in range(width)]
    pred_cols = [Counter(_key(r[j]) for r in pred) for j in range(width)]
    options = [[j for j in range(width) if pred_cols[j] == gold_cols[i]] for i in range(width)]
    if any(not o for o in options):
        return False
    for tried, perm in enumerate(itertools.product(*options)):
        if tried >= MAX_PERMUTATIONS:
            break
        if len(set(perm)) != width:
            continue
        if same([tuple(row[j] for j in perm) for row in pred]):
            return True
    return False


def _counter_key(row: tuple[Any, ...]) -> tuple[tuple[str, str], ...]:
    # repr-based keys make 1 and "1" different while staying hashable for any value.
    return tuple(_key(v) for v in row)


def _parse(sql: str, dialect: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None


def query_is_ordered(sql: str, dialect: str = "sqlite") -> bool:
    """True if the query's *outermost* result has an ORDER BY."""
    tree = _parse(sql, dialect)
    if tree is None:
        return "order by" in " ".join(sql.lower().split())
    if isinstance(tree, exp.Subquery):
        tree = tree.unnest()
    return tree.args.get("order") is not None


def referenced_tables(
    sql: str, dialect: str = "sqlite", schema: SchemaInfo | None = None
) -> set[str]:
    """Tables a query reads (CTE names excluded), resolved to schema spelling if given."""
    tree = _parse(sql, dialect)
    if tree is None:
        return set()
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    names = set()
    for table in tree.find_all(exp.Table):
        name = table.name
        if not name or name.lower() in ctes:
            continue
        if schema is not None:
            info = schema.table(name)
            if info is None:
                continue
            name = info.name
        names.add(name)
    return names


def linking_recall(gold_tables: Iterable[str], linked_tables: Iterable[str]) -> float:
    gold = {t.lower() for t in gold_tables}
    if not gold:
        return 1.0
    linked = {t.lower() for t in linked_tables}
    return len(gold & linked) / len(gold)


def linking_precision(gold_tables: Iterable[str], linked_tables: Iterable[str]) -> float:
    linked = {t.lower() for t in linked_tables}
    if not linked:
        return 0.0
    gold = {t.lower() for t in gold_tables}
    return len(gold & linked) / len(linked)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

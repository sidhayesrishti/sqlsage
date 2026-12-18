"""Reciprocal Rank Fusion and table-level score aggregation.

RRF (Cormack, Clarke & Buettcher, 2009) scores a document by
``sum_i w_i / (k + rank_i)`` over every ranked list it appears in. It only
looks at *ranks*, which is exactly what we need: BM25 scores (unbounded) and
cosine similarities (roughly 0-1) are not comparable, and normalising them
per query is fragile. A document that both retrievers rank moderately well
beats one that a single retriever ranks first, which is the behaviour that
makes hybrid retrieval robust.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlsage.core.types import SchemaDocument, ScoredDocument

#: How much a table's 2nd and 3rd best documents add to its best one.
SUPPORT_DAMPING = 0.3
SUPPORT_DOCS = 2


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredDocument]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[ScoredDocument]:
    """Fuse ranked lists into one, best first (``source="rrf"``).

    Duplicates inside one list count once (at their best rank). Ties are
    broken by the best rank a document reached in any list, then by id, so the
    output is deterministic.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"got {len(weights)} weights for {len(rankings)} rankings")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    docs: dict[str, SchemaDocument] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight <= 0:
            continue
        rank = 0
        seen: set[str] = set()
        for item in ranking:
            doc_id = item.doc.id
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
            docs.setdefault(doc_id, item.doc)

    order = sorted(scores, key=lambda d: (-scores[d], best_rank[d], d))
    if limit is not None:
        order = order[:limit]
    return [ScoredDocument(doc=docs[d], score=scores[d], source="rrf") for d in order]


def score_tables(ranked: Sequence[ScoredDocument]) -> list[tuple[str, float]]:
    """Aggregate document scores into table scores, best first.

    A table scores its best document plus a damped bonus for its next
    :data:`SUPPORT_DOCS` best documents. Several independent hits (the table
    doc, a column, a value) make a table more certain than one hit, but wide
    tables cannot win merely by having many weakly matching columns.
    """
    per_table: dict[str, list[float]] = {}
    first_seen: dict[str, int] = {}
    for i, item in enumerate(ranked):
        per_table.setdefault(item.doc.table, []).append(item.score)
        first_seen.setdefault(item.doc.table, i)

    totals: dict[str, float] = {}
    for table, scores in per_table.items():
        scores.sort(reverse=True)
        totals[table] = scores[0] + SUPPORT_DAMPING * sum(scores[1 : 1 + SUPPORT_DOCS])
    return sorted(totals.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))

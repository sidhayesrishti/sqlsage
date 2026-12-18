"""Join-path completion: add the bridge tables needed to join the selected ones.

Retrieval finds the tables a question is *about*; it rarely finds the tables
needed to *connect* them. "Customers who bought Jazz tracks" retrieves
``Customer`` and ``Genre``, but the SQL also needs ``Invoice``,
``InvoiceLine`` and ``Track``. Leaving them out means the model either
invents a join or fails.

Finding the smallest connecting set is the Steiner tree problem (NP-hard),
so we use the standard greedy shortest-path heuristic. Start from the best
table. Then repeatedly attach the remaining selected table that is closest
to the current tree, adding the intermediate tables of that path as bridges.
Ties go to the higher-ranked table, then to the lexicographically smallest
path, so results are deterministic. Paths longer than ``max_hops`` are not
bridged: a 5-hop join is more likely a retrieval false positive than what
the question means. Such a table is still kept, but reported as
disconnected.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from sqlsage.index.fk_graph import FKGraph


class JoinPlan(BaseModel):
    #: Selected tables (rank order) followed by bridge tables (insertion order).
    tables: list[str]
    bridges: list[str] = Field(default_factory=list)
    #: Selected tables with no path of at most ``max_hops`` to the rest.
    disconnected: list[str] = Field(default_factory=list)


def complete_join_paths(graph: FKGraph, ranked_tables: Sequence[str], *, max_hops: int) -> JoinPlan:
    selected: list[str] = []
    for name in ranked_tables:
        resolved = graph.resolve(name) or name
        if resolved not in selected:
            selected.append(resolved)
    if len(selected) <= 1:
        return JoinPlan(tables=selected)

    tree: list[str] = [selected[0]]
    in_tree = {selected[0]}
    remaining = selected[1:]
    bridges: list[str] = []
    disconnected: list[str] = []

    while remaining:
        best: tuple[int, int, list[str]] | None = None  # (path length, rank, path)
        for rank, table in enumerate(remaining):
            for anchor in tree:
                path = graph.shortest_path(anchor, table, max_hops=max_hops)
                if path is None:
                    continue
                candidate = (len(path), rank, path)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            # Nothing left is reachable from the tree: keep the best one as the
            # root of a separate component and continue from there.
            table = remaining.pop(0)
            disconnected.append(table)
            tree.append(table)
            in_tree.add(table)
            continue

        _, rank, path = best
        target = remaining.pop(rank)
        for node in path[1:-1]:
            if node in in_tree:
                continue
            tree.append(node)
            in_tree.add(node)
            if node in remaining:
                remaining.remove(node)  # a selected table on the path is not a bridge
            else:
                bridges.append(node)
        tree.append(target)
        in_tree.add(target)

    # A disconnected root that a later path reached is connected after all.
    disconnected = [t for t in disconnected if not _attached(graph, t, tree)]
    return JoinPlan(tables=selected + bridges, bridges=bridges, disconnected=disconnected)


def _attached(graph: FKGraph, table: str, tree: Sequence[str]) -> bool:
    return any(graph.joins_between(table, other) for other in tree if other != table)

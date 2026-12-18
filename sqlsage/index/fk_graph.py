"""Foreign-key graph: tables are nodes, join conditions are edges.

Used by join-path completion: if retrieval picks ``customers`` and ``tracks``,
the shortest path ``customers - invoices - invoice_lines - tracks`` tells us
which bridge tables the generator needs to write the joins.

The graph is undirected (a join works both ways) and each edge keeps the list
of join conditions between the two tables (there can be several, e.g. a
``flights`` table with ``origin`` and ``destination`` both referencing
``airports``). Self-references (``employees.reports_to``) are kept as join
metadata but never create a path.

Many real databases — and a fair share of benchmark ones — do not declare
foreign keys. With ``infer=True`` we add edges from naming conventions, only
between tables with no declared edge, and mark them ``inferred``:

* ``orders.customer_id`` -> ``customers.customer_id`` when the target's
  single-column primary key has the same (non-generic) name;
* ``orders.customer_id`` -> ``customers.id`` when the column is
  ``<singular target>_id``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from sqlsage.core.types import SchemaInfo, TableInfo
from sqlsage.index.tokenize import stem

_GENERIC_KEYS = {"id", "key", "pk", "code", "name"}


def _join(
    src: str, src_cols: Sequence[str], dst: str, dst_cols: Sequence[str], *, inferred: bool
) -> dict[str, Any]:
    return {
        "from_table": src,
        "from_columns": list(src_cols),
        "to_table": dst,
        "to_columns": list(dst_cols),
        "inferred": inferred,
    }


def join_sql(join: dict[str, Any]) -> str:
    return " AND ".join(
        f"{join['from_table']}.{a} = {join['to_table']}.{b}"
        for a, b in zip(join["from_columns"], join["to_columns"], strict=False)
    )


class FKGraph:
    FILE_NAME = "fk_graph.json"

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self.self_references: dict[str, list[dict[str, Any]]] = {}
        self._canonical: dict[str, str] = {}

    # -- construction -----------------------------------------------------

    @classmethod
    def from_schema(cls, schema: SchemaInfo, *, infer: bool = True) -> FKGraph:
        g = cls()
        for table in schema.tables:
            g._add_node(table.name)
        for table in schema.tables:
            for fk in table.foreign_keys:
                ref = schema.table(fk.ref_table)
                if ref is None:
                    continue  # FK to a table outside the introspected schema
                g._add_join(_join(table.name, fk.columns, ref.name, fk.ref_columns, inferred=False))
        if infer:
            for join in _infer_joins(schema):
                a, b = join["from_table"], join["to_table"]
                if not g.graph.has_edge(a, b):
                    g._add_join(join)
        return g

    def _add_node(self, table: str) -> None:
        self.graph.add_node(table)
        self._canonical[table.lower()] = table

    def _add_join(self, join: dict[str, Any]) -> None:
        a, b = join["from_table"], join["to_table"]
        if a == b:
            self.self_references.setdefault(a, []).append(join)
            return
        if self.graph.has_edge(a, b):
            self.graph.edges[a, b]["joins"].append(join)
        else:
            self.graph.add_edge(a, b, joins=[join])

    # -- queries ----------------------------------------------------------

    def resolve(self, table: str) -> str | None:
        return self._canonical.get(table.lower())

    @property
    def tables(self) -> list[str]:
        return list(self.graph.nodes)

    def neighbors(self, table: str) -> list[str]:
        name = self.resolve(table)
        return sorted(self.graph.neighbors(name)) if name else []

    def joins_between(self, a: str, b: str) -> list[dict[str, Any]]:
        a_name, b_name = self.resolve(a), self.resolve(b)
        if a_name is None or b_name is None or not self.graph.has_edge(a_name, b_name):
            return []
        return list(self.graph.edges[a_name, b_name]["joins"])

    def shortest_path(self, a: str, b: str, *, max_hops: int | None = None) -> list[str] | None:
        """Tables on the shortest join path from ``a`` to ``b`` (inclusive), or ``None``.

        Ties are broken deterministically (lexicographically smallest path), so
        retrieval results are reproducible.
        """
        a_name, b_name = self.resolve(a), self.resolve(b)
        if a_name is None or b_name is None:
            return None
        if a_name == b_name:
            return [a_name]
        try:
            paths = list(nx.all_shortest_paths(self.graph, a_name, b_name))
        except nx.NetworkXNoPath:
            return None
        best = min(paths)
        if max_hops is not None and len(best) - 1 > max_hops:
            return None
        return best

    def connected(self, tables: Iterable[str]) -> bool:
        names = [n for t in tables if (n := self.resolve(t))]
        return len(names) <= 1 or nx.is_connected(self.graph.subgraph(names))

    # -- persistence ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.graph.nodes),
            "edges": [
                {"a": a, "b": b, "joins": data["joins"]}
                for a, b, data in self.graph.edges(data=True)
            ],
            "self_references": self.self_references,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FKGraph:
        g = cls()
        for node in data["nodes"]:
            g._add_node(node)
        for edge in data["edges"]:
            g.graph.add_edge(edge["a"], edge["b"], joins=edge["joins"])
        g.self_references = data.get("self_references", {})
        return g

    def save(self, directory: Path) -> Path:
        path = directory / self.FILE_NAME
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: Path) -> FKGraph:
        return cls.from_dict(json.loads((directory / cls.FILE_NAME).read_text(encoding="utf-8")))


def _single_pk(table: TableInfo) -> str | None:
    return table.primary_key[0] if len(table.primary_key) == 1 else None


def _infer_joins(schema: SchemaInfo) -> list[dict[str, Any]]:
    by_pk_name: dict[str, list[TableInfo]] = {}
    by_singular: dict[str, TableInfo] = {}
    for table in schema.tables:
        if table.is_view:
            continue
        pk = _single_pk(table)
        if pk:
            by_pk_name.setdefault(pk.lower(), []).append(table)
        by_singular[stem(table.name.lower())] = table

    joins: list[dict[str, Any]] = []
    for table in schema.tables:
        declared = {c.lower() for fk in table.foreign_keys for c in fk.columns}
        own_pk = (_single_pk(table) or "").lower()
        for col in table.columns:
            name = col.name.lower()
            if name in declared:
                continue
            # Rule 1: same name as another table's single-column PK.
            if name not in _GENERIC_KEYS and name != own_pk:
                for target in by_pk_name.get(name, []):
                    if target.name != table.name:
                        joins.append(
                            _join(table.name, [col.name], target.name, [_single_pk(target) or ""],
                                  inferred=True)
                        )  # fmt: skip
            # Rule 2: <singular target>_id -> target.id
            for suffix in ("_id", "id"):
                if name.endswith(suffix) and len(name) > len(suffix):
                    target = by_singular.get(stem(name[: -len(suffix)].rstrip("_")))
                    pk = _single_pk(target) if target else None
                    if target and target.name != table.name and pk and pk.lower() == "id":
                        joins.append(
                            _join(table.name, [col.name], target.name, [pk], inferred=True)
                        )
                    break
    return joins

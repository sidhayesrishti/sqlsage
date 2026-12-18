"""Render a schema subset as compact DDL that fits a token budget.

Output looks like this::

    CREATE TABLE Customer (
      CustomerId INTEGER PRIMARY KEY,
      Country NVARCHAR(40),  -- question value: 'Germany'; e.g. 'USA', 'Canada', 'Brazil'
      SupportRepId INTEGER REFERENCES Employee(EmployeeId)
      -- other columns: Company, Address, Phone
    );

DDL is the format code models have seen most, and inline ``REFERENCES``
puts every join condition right next to the column it is about. Sample values
are ``--`` comments, so the block is still roughly valid SQL.

When the subset is over budget, detail is removed in a fixed order, cheapest
loss first:

1. ``FULL``: every column, with sample values on every column.
2. ``KEY_SAMPLES``: every column, but sample values only on *kept* columns
   (linked by retrieval or matched by a question value).
3. ``PRUNED``: per table, starting with the least relevant (bridges are last
   in the list, so they go first). Only key, join and kept columns get a
   definition; the rest are listed by name in one comment, so the model
   still knows they exist.

Dropping whole tables is the linker's decision, not ours (it must recompute
the join path). Token counts are estimated as ``len(text) / 3.5``. DDL is
denser than prose, and there is no tokenizer for an arbitrary local model.
The estimate only needs to be stable and roughly right.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from sqlsage.core.types import ColumnInfo, TableInfo, ValueMatch
from sqlsage.index.fk_graph import FKGraph, join_sql

CHARS_PER_TOKEN = 3.5

_SIMPLE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED = frozenset(
    """
    all and as asc between by case check column constraint create cross default desc distinct
    else end except exists false fetch for foreign from full grant group having in index inner
    intersect into is join key left like limit natural not null offset on or order outer primary
    references right select table then to true union unique user using values when where window
    with
    """.split()  # noqa: SIM905 - a word block is easier to maintain than a list literal
)
_UNQUOTED_TYPES = re.compile(r"INT|REAL|NUM|DEC|FLOAT|DOUBLE|SERIAL|MONEY|BOOL", re.IGNORECASE)


class Detail(IntEnum):
    FULL = 0
    KEY_SAMPLES = 1
    PRUNED = 2


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


@dataclass
class RenderedSubset:
    ddl: str
    tables: list[TableInfo]
    token_estimate: int
    fits: bool
    pruned_tables: list[str] = field(default_factory=list)


def _lower_set(items: Sequence[str] | set[str]) -> set[str]:
    return {i.lower() for i in items}


class SchemaRenderer:
    def __init__(
        self, graph: FKGraph | None = None, *, dialect: str = "sqlite", max_samples: int = 5
    ) -> None:
        self.graph = graph
        self.dialect = dialect
        self.max_samples = max_samples

    # -- public -----------------------------------------------------------

    def render(
        self,
        tables: Sequence[TableInfo],
        *,
        keep: Mapping[str, set[str]] | None = None,
        value_matches: Sequence[ValueMatch] = (),
        budget: int | None = None,
    ) -> RenderedSubset:
        """Render ``tables`` (most relevant first) within ``budget`` tokens if possible.

        ``keep`` maps a table name to column names that must stay visible with
        their sample values. The result has ``fits=False`` if even the most
        compact rendering is over budget.
        """
        keep_l = {t.lower(): _lower_set(cols) for t, cols in (keep or {}).items()}
        hits: dict[tuple[str, str], list[str]] = {}
        for m in value_matches:
            hits.setdefault((m.table.lower(), m.column.lower()), [])
            if m.value not in hits[(m.table.lower(), m.column.lower())]:
                hits[(m.table.lower(), m.column.lower())].append(m.value)

        levels = [Detail.FULL] * len(tables)
        result = self._render_all(tables, levels, keep_l, hits)
        if budget is None or result.token_estimate <= budget:
            result.fits = True
            return result

        levels = [Detail.KEY_SAMPLES] * len(tables)
        result = self._render_all(tables, levels, keep_l, hits)
        for i in reversed(range(len(tables))):
            if result.token_estimate <= budget:
                break
            levels[i] = Detail.PRUNED
            result = self._render_all(tables, levels, keep_l, hits)
        result.fits = result.token_estimate <= budget
        return result

    def quote(self, name: str) -> str:
        needs = not _SIMPLE_IDENT.match(name) or name.lower() in _RESERVED
        if self.dialect == "postgres" and name != name.lower():
            needs = True  # unquoted identifiers fold to lower case in Postgres
        if not needs:
            return name
        return '"' + name.replace('"', '""') + '"'

    # -- internals ----------------------------------------------------------

    def _render_all(
        self,
        tables: Sequence[TableInfo],
        levels: Sequence[Detail],
        keep: dict[str, set[str]],
        hits: dict[tuple[str, str], list[str]],
    ) -> RenderedSubset:
        names = {t.name.lower() for t in tables}
        join_cols = self._join_columns(tables, names)
        blocks: list[str] = []
        shown: list[TableInfo] = []
        pruned: list[str] = []
        for table, level in zip(tables, levels, strict=True):
            text, table_shown, was_pruned = self._render_table(
                table,
                level,
                keep.get(table.name.lower(), set()),
                {c for (t, c) in hits if t == table.name.lower()},
                hits,
                names,
                join_cols.get(table.name.lower(), set()),
            )
            blocks.append(text)
            shown.append(table_shown)
            if was_pruned:
                pruned.append(table.name)
        hints = self._inferred_join_hints(tables)
        if hints:
            blocks.append("\n".join(["-- Inferred joins (no declared foreign key):", *hints]))
        ddl = "\n\n".join(blocks)
        return RenderedSubset(
            ddl=ddl,
            tables=shown,
            token_estimate=estimate_tokens(ddl),
            fits=False,
            pruned_tables=pruned,
        )

    def _join_columns(self, tables: Sequence[TableInfo], names: set[str]) -> dict[str, set[str]]:
        """Columns needed to join tables *within* the subset, per table."""
        cols: dict[str, set[str]] = {t.name.lower(): set() for t in tables}
        for table in tables:
            for fk in table.foreign_keys:
                ref = fk.ref_table.lower()
                if ref in names:
                    cols[table.name.lower()].update(c.lower() for c in fk.columns)
                    cols[ref].update(c.lower() for c in fk.ref_columns)
        if self.graph is not None:
            for join in self._graph_joins(tables):
                cols.setdefault(join["from_table"].lower(), set()).update(
                    c.lower() for c in join["from_columns"]
                )
                cols.setdefault(join["to_table"].lower(), set()).update(
                    c.lower() for c in join["to_columns"]
                )
        return cols

    def _graph_joins(self, tables: Sequence[TableInfo]) -> list[dict]:
        if self.graph is None:
            return []
        out: list[dict] = []
        for i, a in enumerate(tables):
            for b in tables[i + 1 :]:
                out.extend(self.graph.joins_between(a.name, b.name))
        return out

    def _inferred_join_hints(self, tables: Sequence[TableInfo]) -> list[str]:
        return [f"--   {join_sql(j)}" for j in self._graph_joins(tables) if j.get("inferred")]

    def _render_table(
        self,
        table: TableInfo,
        level: Detail,
        keep: set[str],
        hit_cols: set[str],
        hits: dict[tuple[str, str], list[str]],
        names: set[str],
        join_cols: set[str],
    ) -> tuple[str, TableInfo, bool]:
        pk = [c.lower() for c in table.primary_key]
        single_pk = pk[0] if len(pk) == 1 else None
        inline_fks = {
            fk.columns[0].lower(): fk
            for fk in table.foreign_keys
            if len(fk.columns) == 1 and fk.ref_table.lower() in names
        }
        composite_fks = [
            fk for fk in table.foreign_keys if len(fk.columns) > 1 and fk.ref_table.lower() in names
        ]
        must_show = keep | hit_cols | join_cols | set(pk)

        if level is Detail.PRUNED:
            visible = [c for c in table.columns if c.name.lower() in must_show]
            if not visible:
                visible = table.columns[:1]
        else:
            visible = list(table.columns)
        visible_names = {c.name.lower() for c in visible}
        omitted = [c.name for c in table.columns if c.name.lower() not in visible_names]

        key_cols = (
            set(pk) | join_cols | {c.lower() for fk in table.foreign_keys for c in fk.columns}
        )
        items: list[tuple[str, str | None]] = []
        shown_columns: list[ColumnInfo] = []
        for col in visible:
            lname = col.name.lower()
            definition = f"{self.quote(col.name)} {col.type}"
            if lname == single_pk:
                definition += " PRIMARY KEY"
            fk = inline_fks.get(lname)
            if fk is not None:
                definition += (
                    f" REFERENCES {self.quote(fk.ref_table)}({self.quote(fk.ref_columns[0])})"
                )
            # Surrogate keys ("e.g. 1, 2, 3") are pure token cost: never sample them.
            show_samples = lname not in key_cols and (
                level is Detail.FULL or lname in keep or lname in hit_cols
            )
            col_hits = hits.get((table.name.lower(), lname), [])
            samples = (
                [v for v in col.sample_values if v not in col_hits][: self.max_samples]
                if show_samples
                else []
            )
            items.append((definition, self._comment(col, col_hits, samples)))
            shown_columns.append(
                col.model_copy(update={"sample_values": samples, "known_values": []})
            )
        if len(pk) > 1:
            items.append(
                (f"PRIMARY KEY ({', '.join(self.quote(c) for c in table.primary_key)})", None)
            )
        for fk in composite_fks:
            cols = ", ".join(self.quote(c) for c in fk.columns)
            refs = ", ".join(self.quote(c) for c in fk.ref_columns)
            items.append(
                (f"FOREIGN KEY ({cols}) REFERENCES {self.quote(fk.ref_table)}({refs})", None)
            )

        lines: list[str] = []
        if table.description:
            lines.append(f"-- {table.description}")
        header = f"CREATE TABLE {self.quote(table.name)} ("
        lines.append(header + ("  -- view" if table.is_view else ""))
        for i, (definition, comment) in enumerate(items):
            line = "  " + definition + ("," if i < len(items) - 1 else "")
            if comment:
                line += f"  -- {comment}"
            lines.append(line)
        if omitted:
            lines.append("  -- other columns: " + ", ".join(omitted))
        lines.append(");")

        shown = table.model_copy(update={"columns": shown_columns})
        return "\n".join(lines), shown, bool(omitted)

    def _comment(self, col: ColumnInfo, hits: Sequence[str], samples: Sequence[str]) -> str | None:
        parts: list[str] = []
        if col.description:
            parts.append(col.description.rstrip("."))
        if hits:
            parts.append("question value: " + ", ".join(self._literal(col, v) for v in hits))
        if samples:
            parts.append("e.g. " + ", ".join(self._literal(col, v) for v in samples))
        return "; ".join(parts) or None

    @staticmethod
    def _literal(col: ColumnInfo, value: str) -> str:
        if _UNQUOTED_TYPES.search(col.type) and re.fullmatch(r"-?\d+(\.\d+)?", value):
            return value
        return "'" + value.replace("'", "''") + "'"

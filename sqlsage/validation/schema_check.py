"""Static check that every table and column in a query exists.

This runs before EXPLAIN for two reasons:

* **better feedback**: "Column 'Track.Length' does not exist; did you mean
  Track.Milliseconds? Columns of Track: ..." is much more actionable for a
  small model than ``no such column: Length``;
* **schema widening**: each issue carries the offending identifier, which the
  correction loop passes to ``linker.widen`` so the next attempt can see the
  missing table or column.

It also catches a silent SQLite misfeature: an unknown double-quoted
identifier (``WHERE Country = "Germany"``) is treated as a *string literal*,
so the query runs but means something else.

Scope handling uses sqlglot's scope analysis: CTEs and derived tables are
checked against their output column names. Each column is checked in the
innermost SELECT that contains it, so correlated subqueries resolve through
enclosing scopes. Anything the checker cannot analyse is left to EXPLAIN. It
must never reject valid SQL, so when unsure it accepts.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import dataclass, field

from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

from sqlsage.core.types import IssueKind, SchemaInfo, TableInfo, ValidationIssue

#: Implicit columns that exist on every SQLite rowid table.
_SQLITE_IMPLICIT = frozenset({"rowid", "oid", "_rowid_"})
#: Columns listed in a "did you mean" / "columns of" hint.
_MAX_LISTED = 25


@dataclass
class _Sources:
    tables: dict[str, TableInfo] = field(default_factory=dict)  # alias -> real table
    derived: dict[str, set[str] | None] = field(default_factory=dict)  # alias -> outputs
    unknown: set[str] = field(default_factory=set)  # aliases of tables not in the schema

    def has_column(self, name: str) -> bool:
        lowered = name.lower()
        return any(t.column(name) for t in self.tables.values()) or any(
            cols is None or lowered in cols for cols in self.derived.values()
        )


def _suggest(name: str, candidates: Iterable[str]) -> list[str]:
    by_lower = {c.lower(): c for c in candidates}
    return [by_lower[m] for m in difflib.get_close_matches(name.lower(), list(by_lower), n=3)]


def _column_list(table: TableInfo) -> str:
    names = [c.name for c in table.columns]
    more = f", ... (+{len(names) - _MAX_LISTED})" if len(names) > _MAX_LISTED else ""
    return ", ".join(names[:_MAX_LISTED]) + more


def _owner(node: exp.Expression) -> exp.Expression | None:
    """The innermost query (SELECT or set operation) containing ``node``."""
    return node.find_ancestor(exp.Select, exp.SetOperation)


class SchemaChecker:
    def __init__(self, schema: SchemaInfo) -> None:
        self.schema = schema
        self.sqlite = schema.dialect == "sqlite"

    def check(self, expression: exp.Expression) -> list[ValidationIssue]:
        try:
            scopes = traverse_scope(expression)
        except (SqlglotError, KeyError, ValueError, AttributeError):
            return []  # unusual constructs: let EXPLAIN be the judge

        issues: dict[tuple[IssueKind, str], ValidationIssue] = {}
        sources_cache: dict[int, _Sources] = {}

        def add(kind: IssueKind, identifier: str, message: str) -> None:
            issues.setdefault((kind, identifier.lower()), ValidationIssue(
                kind=kind, identifier=identifier, message=message
            ))  # fmt: skip

        def sources(scope: Scope) -> _Sources:
            cached = sources_cache.get(id(scope))
            if cached is not None:
                return cached
            result = _Sources()
            for alias, source in scope.sources.items():
                if isinstance(source, exp.Table):
                    info = self.schema.table(source.name)
                    if info is None:
                        result.unknown.add(alias.lower())
                        hint = _suggest(source.name, (t.name for t in self.schema.tables))
                        add(
                            IssueKind.UNKNOWN_TABLE,
                            source.name,
                            f"Table {source.name!r} does not exist."
                            + (f" Did you mean {', '.join(hint)}?" if hint else ""),
                        )
                    else:
                        result.tables[alias.lower()] = info
                elif isinstance(source, Scope):
                    query = source.expression
                    selects = getattr(query, "selects", [])
                    if any(isinstance(s, exp.Star) or s.is_star for s in selects):
                        result.derived[alias.lower()] = None
                    else:
                        result.derived[alias.lower()] = {n.lower() for n in query.named_selects}
                else:
                    result.derived[alias.lower()] = None  # table function, VALUES ...
            sources_cache[id(scope)] = result
            return result

        for scope in scopes:
            if isinstance(scope.expression, exp.SetOperation):
                continue  # its ORDER BY refers to output names
            own = sources(scope)
            uses_using = any(
                j.args.get("using") or (j.args.get("method") or "").upper() == "NATURAL"
                for j in scope.expression.args.get("joins") or []
            )
            aliases = {
                s.alias.lower() for s in scope.expression.expressions if isinstance(s, exp.Alias)
            }
            for column in scope.columns:
                if _owner(column) is not scope.expression:
                    continue  # belongs to a nested query; checked in its own scope
                if isinstance(column.this, exp.Star) or not column.name:
                    continue
                if column.table:
                    self._check_qualified(column, scope, own, sources, add)
                else:
                    self._check_bare(column, scope, own, sources, aliases, uses_using, add)
        return list(issues.values())

    # -- column checks --------------------------------------------------------

    def _check_qualified(self, column, scope, own, sources, add) -> None:  # type: ignore[no-untyped-def]
        qualifier, name = column.table, column.name
        current: Scope | None = scope
        while current is not None:  # the qualifier may be an outer alias (correlation)
            src = own if current is scope else sources(current)
            q = qualifier.lower()
            if q in src.unknown:
                return
            if q in src.tables:
                table = src.tables[q]
                if table.column(name) is None and not self._implicit(name):
                    hint = _suggest(name, (c.name for c in table.columns))
                    add(
                        IssueKind.UNKNOWN_COLUMN,
                        f"{table.name}.{name}",
                        f"Column {table.name}.{name} does not exist."
                        + (f" Did you mean {', '.join(hint)}?" if hint else "")
                        + f" Columns of {table.name}: {_column_list(table)}.",
                    )
                return
            if q in src.derived:
                outputs = src.derived[q]
                if outputs is not None and name.lower() not in outputs:
                    add(
                        IssueKind.UNKNOWN_COLUMN,
                        name,
                        f"Column {name!r} is not an output of subquery/CTE {qualifier!r} "
                        f"(it returns: {', '.join(sorted(outputs))}).",
                    )
                return
            current = current.parent
        real = self.schema.table(qualifier)
        if real is not None:
            message = (
                f"{qualifier}.{name} refers to table {real.name}, which is not in the FROM "
                f"clause. Join {real.name} or use the alias it was given."
            )
        else:
            message = (
                f"{qualifier}.{name} uses {qualifier!r}, which is not a table or alias "
                "in the query."
            )
        add(IssueKind.UNKNOWN_TABLE, qualifier, message)

    def _check_bare(self, column, scope, own, sources, aliases, uses_using, add) -> None:  # type: ignore[no-untyped-def]
        name = column.name
        if name.lower() in aliases or self._implicit(name):
            return
        owners = [t for t in own.tables.values() if t.column(name) is not None]
        in_derived = any(c is None or name.lower() in c for c in own.derived.values())
        if owners:
            if len(owners) > 1 and not in_derived and not uses_using:
                qualified = ", ".join(f"{t.name}.{t.column(name).name}" for t in owners)  # type: ignore[union-attr]
                add(
                    IssueKind.AMBIGUOUS_COLUMN,
                    name,
                    f"Column {name!r} is ambiguous: it exists in {qualified}. "
                    "Qualify it with a table name or alias.",
                )
            return
        if in_derived or own.unknown:
            return
        parent = scope.parent
        while parent is not None:  # correlated reference to an outer query
            if sources(parent).has_column(name):
                return
            parent = parent.parent

        if column.this.args.get("quoted") and not self.schema_has_column(name):
            add(
                IssueKind.UNKNOWN_COLUMN,
                name,
                f"\"{name}\" is not a column. Use single quotes for string values: '{name}'.",
            )
            return
        in_query = list(own.tables.values())
        elsewhere = [t.name for t in self.schema.tables if t.column(name) and t not in in_query]
        candidates = [c.name for t in in_query for c in t.columns]
        hint = _suggest(name, candidates)
        message = (
            f"Column {name!r} does not exist in "
            + (", ".join(t.name for t in in_query) if in_query else "the query's tables")
            + "."
        )
        if elsewhere:
            message += f" It exists in {', '.join(elsewhere[:5])}: join that table."
        elif hint:
            message += f" Did you mean {', '.join(hint)}?"
        elif len(in_query) == 1:
            message += f" Columns of {in_query[0].name}: {_column_list(in_query[0])}."
        add(IssueKind.UNKNOWN_COLUMN, name, message)

    def schema_has_column(self, name: str) -> bool:
        return any(t.column(name) for t in self.schema.tables)

    def _implicit(self, name: str) -> bool:
        return self.sqlite and name.lower() in _SQLITE_IMPLICIT


def check_schema(expression: exp.Expression, schema: SchemaInfo) -> list[ValidationIssue]:
    return SchemaChecker(schema).check(expression)

"""Structural introspection: tables, columns, types, primary and foreign keys.

Introspection goes through the executor's *read-only* engine (SQLite pragmas
are permitted by the authorizer; Postgres reads the catalog inside read-only
sessions), so indexing a database can never modify it either.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

from sqlsage.core.errors import DatabaseConnectionError
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ColumnInfo, ForeignKey, SchemaInfo, TableInfo
from sqlsage.execution.safe_executor import SafeExecutor

log = get_logger(__name__)

#: SQLite's internal tables are never user data.
_SYSTEM_PREFIXES = ("sqlite_",)


def _type_name(col: dict[str, Any]) -> str:
    try:
        rendered = str(col["type"])
    except Exception:  # noqa: BLE001 - some dialect types refuse to compile without a dialect
        rendered = type(col["type"]).__name__
    # SQLite columns declared without a type come back as NullType -> "NULL".
    return rendered if rendered and rendered != "NULL" else "ANY"


def introspect(
    executor: SafeExecutor,
    *,
    db_schema: str | None = None,
    include_views: bool = True,
) -> SchemaInfo:
    """Read the database structure into a :class:`SchemaInfo` (no data access)."""
    started = time.perf_counter()
    try:
        inspector = inspect(executor.engine)
        table_names = sorted(inspector.get_table_names(schema=db_schema))
        view_names = sorted(inspector.get_view_names(schema=db_schema)) if include_views else []
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(f"Could not introspect database: {exc}") from exc

    tables: list[TableInfo] = []
    for name, is_view in [(t, False) for t in table_names] + [(v, True) for v in view_names]:
        if name.lower().startswith(_SYSTEM_PREFIXES):
            continue
        try:
            tables.append(_table(inspector, name, db_schema, is_view=is_view))
        except SQLAlchemyError as exc:
            # One unreadable object (e.g. a broken view) should not sink indexing.
            log.warning("introspect.table_failed", table=name, error=str(exc))

    schema = SchemaInfo(dialect=executor.dialect, tables=tables)
    log.info(
        "introspect.done",
        tables=len(tables),
        columns=sum(len(t.columns) for t in tables),
        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return schema


def _table(inspector: Any, name: str, db_schema: str | None, *, is_view: bool) -> TableInfo:
    raw_columns = inspector.get_columns(name, schema=db_schema)
    if is_view:
        pk: list[str] = []
        fks: list[ForeignKey] = []
    else:
        pk = list(
            inspector.get_pk_constraint(name, schema=db_schema).get("constrained_columns") or []
        )
        fks = []
        for fk in inspector.get_foreign_keys(name, schema=db_schema):
            ref_columns = list(fk.get("referred_columns") or [])
            if not fk.get("referred_table") or not fk.get("constrained_columns"):
                continue
            # SQLite allows "REFERENCES t" with no column: it means t's primary key.
            if not ref_columns:
                ref_pk = inspector.get_pk_constraint(fk["referred_table"], schema=db_schema)
                ref_columns = list(ref_pk.get("constrained_columns") or [])
            fks.append(
                ForeignKey(
                    columns=list(fk["constrained_columns"]),
                    ref_table=fk["referred_table"],
                    ref_columns=ref_columns,
                )
            )
    pk_set = {c.lower() for c in pk}
    columns = [
        ColumnInfo(
            name=c["name"],
            type=_type_name(c),
            nullable=bool(c.get("nullable", True)),
            primary_key=c["name"].lower() in pk_set,
            description=c.get("comment") or None,
        )
        for c in raw_columns
    ]
    comment = None
    if not is_view:
        try:
            comment = inspector.get_table_comment(name, schema=db_schema).get("text")
        except (NotImplementedError, SQLAlchemyError):
            comment = None  # SQLite has no table comments
    return TableInfo(
        name=name,
        columns=columns,
        primary_key=pk,
        foreign_keys=fks,
        is_view=is_view,
        description=comment or None,
    )

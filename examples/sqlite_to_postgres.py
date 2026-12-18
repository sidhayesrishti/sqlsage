"""Copy a SQLite database into another database (e.g. PostgreSQL).

Used by docker-compose to seed Postgres with Chinook, so the stack has a
Postgres database to query out of the box:

    python examples/sqlite_to_postgres.py examples/chinook.db \\
        postgresql+psycopg://sqlsage:sqlsage@localhost:5432/chinook --snake-case

* Column types are mapped to their portable SQLAlchemy equivalents
  (``NVARCHAR(40)`` becomes ``VARCHAR(40)``, ``NUMERIC(10, 2)`` stays numeric, ...).
* ``--snake-case`` renames ``InvoiceLine.InvoiceId`` to ``invoice_line.invoice_id``.
  It's the idiomatic Postgres style, and it spares the model from double-quoting
  every mixed-case identifier.
* Foreign keys are added *after* the data is loaded, so self-references
  (``Employee.ReportsTo``) load in any row order.
* ``--if-empty`` makes the script idempotent: it does nothing if the target already
  has tables, so ``docker compose up`` can run it on every start.

This script *writes* to the target, so it intentionally does not go through
SQLSage's read-only executor.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable

from sqlalchemy import (
    Column,
    ForeignKeyConstraint,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    create_engine,
    inspect,
    select,
)
from sqlalchemy.schema import AddConstraint

BATCH = 1000


def snake(name: str) -> str:
    """``InvoiceLine`` -> ``invoice_line``, ``CustomerId`` -> ``customer_id``."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return re.sub(r"\W+", "_", name).lower()


def normalise_url(url: str) -> str:
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def copy_database(source_url: str, target_url: str, *, snake_case: bool, if_empty: bool) -> int:
    """Copy every table; return the number of rows copied (0 if skipped)."""
    rename = snake if snake_case else (lambda n: n)
    source = create_engine(source_url)
    target = create_engine(normalise_url(target_url))
    try:
        if if_empty and inspect(target).get_table_names():
            print("Target already has tables; nothing to do (--if-empty).")
            return 0
        src_meta = MetaData()
        src_meta.reflect(source)
        dst_meta = MetaData()
        tables: dict[str, Table] = {}
        for src in src_meta.sorted_tables:
            columns = [
                Column(rename(c.name), c.type.as_generic(), nullable=c.nullable)
                for c in src.columns
            ]
            pk = [rename(c.name) for c in src.primary_key.columns]
            constraints = [PrimaryKeyConstraint(*pk)] if pk else []
            tables[src.name] = Table(rename(src.name), dst_meta, *columns, *constraints)

        def foreign_keys(src: Table) -> list[ForeignKeyConstraint]:
            return [
                ForeignKeyConstraint(
                    [rename(c.name) for c in fk.columns],
                    [
                        f"{rename(fk.referred_table.name)}.{rename(e.column.name)}"
                        for e in fk.elements
                    ],
                )
                for fk in src.foreign_key_constraints
            ]

        # SQLite cannot ALTER TABLE ... ADD CONSTRAINT (and does not enforce FKs by
        # default), so there the keys are declared up front.
        late_fks = target.dialect.name != "sqlite"
        if not late_fks:
            for src in src_meta.sorted_tables:
                for constraint in foreign_keys(src):
                    tables[src.name].append_constraint(constraint)
        dst_meta.create_all(target)

        total = 0
        with source.connect() as read, target.begin() as write:
            for src in src_meta.sorted_tables:
                dst = tables[src.name]
                mapping = {c.name: rename(c.name) for c in src.columns}
                total += _copy_rows(read, write, src, dst, mapping)
            for src in src_meta.sorted_tables if late_fks else []:
                for constraint in foreign_keys(src):
                    tables[src.name].append_constraint(constraint)
                    write.execute(AddConstraint(constraint))
        print(f"Copied {len(tables)} tables, {total} rows.")
        return total
    finally:
        source.dispose()
        target.dispose()


def _copy_rows(read, write, src: Table, dst: Table, mapping: dict[str, str]) -> int:  # type: ignore[no-untyped-def]
    count = 0
    result = read.execution_options(stream_results=True).execute(select(src))
    while True:
        rows = result.fetchmany(BATCH)
        if not rows:
            break
        write.execute(dst.insert(), [_renamed(row._mapping, mapping) for row in rows])
        count += len(rows)
    return count


def _renamed(row, mapping: dict[str, str]) -> dict:  # type: ignore[no-untyped-def]
    return {mapping[k]: v for k, v in row.items()}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sqlite_path", help="Source SQLite database file")
    parser.add_argument("target_url", help="Target SQLAlchemy URL (e.g. postgresql://...)")
    parser.add_argument("--snake-case", action="store_true", help="Rename to snake_case")
    parser.add_argument("--if-empty", action="store_true", help="Skip if the target has tables")
    args = parser.parse_args(list(argv) if argv is not None else None)
    copy_database(
        f"sqlite:///{args.sqlite_path}",
        args.target_url,
        snake_case=args.snake_case,
        if_empty=args.if_empty,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Render a schema into retrievable table and column documents.

Two text views are produced per document:

* ``doc.text`` — natural language for the dense retriever ("Column first name
  in table customer. Type TEXT. Example values: ..."), with identifiers
  humanised so the embedding model sees words rather than ``FirstName``.
* :func:`bm25_tokens` — a bag of identifier-aware tokens for BM25, with the
  table/column name tokens repeated (a cheap field boost) and the column's
  full low-cardinality value set appended.
"""

from __future__ import annotations

from sqlsage.core.types import DocKind, SchemaDocument, SchemaInfo, TableInfo
from sqlsage.index.tokenize import humanize, identifier_tokens, tokenize

#: How many times name tokens are repeated in the BM25 bag (field boost).
NAME_BOOST = 3
#: Example values included in the dense text (the full set goes to BM25).
DENSE_VALUES = 5


def _table_text(table: TableInfo) -> str:
    kind = "View" if table.is_view else "Table"
    parts = [f"{kind} {humanize(table.name)} ({table.name})."]
    if table.description:
        parts.append(table.description.rstrip(".") + ".")
    parts.append("Columns: " + ", ".join(humanize(c.name) for c in table.columns) + ".")
    if table.foreign_keys:
        refs = sorted({humanize(fk.ref_table) for fk in table.foreign_keys})
        parts.append("Related to: " + ", ".join(refs) + ".")
    return " ".join(parts)


def _column_text(table: TableInfo, column_index: int) -> str:
    col = table.columns[column_index]
    parts = [
        f"Column {humanize(col.name)} ({col.name}) in table {humanize(table.name)}.",
        f"Type {col.type}.",
    ]
    if col.primary_key:
        parts.append("Primary key.")
    for fk in table.foreign_keys:
        if col.name in fk.columns:
            parts.append(f"References {humanize(fk.ref_table)}.")
    if col.description:
        parts.append(col.description.rstrip(".") + ".")
    if col.sample_values:
        parts.append("Example values: " + ", ".join(col.sample_values[:DENSE_VALUES]) + ".")
    return " ".join(parts)


def build_documents(schema: SchemaInfo) -> list[SchemaDocument]:
    docs: list[SchemaDocument] = []
    for table in schema.tables:
        docs.append(
            SchemaDocument(
                id=SchemaDocument.table_id(table.name),
                kind=DocKind.TABLE,
                table=table.name,
                text=_table_text(table),
            )
        )
        for i, col in enumerate(table.columns):
            docs.append(
                SchemaDocument(
                    id=SchemaDocument.column_id(table.name, col.name),
                    kind=DocKind.COLUMN,
                    table=table.name,
                    column=col.name,
                    text=_column_text(table, i),
                    values=list(col.known_values),
                )
            )
    return docs


def bm25_tokens(doc: SchemaDocument, schema: SchemaInfo) -> list[str]:
    table = schema.table(doc.table)
    tokens: list[str] = identifier_tokens(doc.table) * NAME_BOOST
    if doc.kind is DocKind.TABLE:
        if table is not None:
            for col in table.columns:
                tokens += identifier_tokens(col.name)
            if table.description:
                tokens += tokenize(table.description)
        return tokens

    assert doc.column is not None
    tokens += identifier_tokens(doc.column) * NAME_BOOST
    col = table.column(doc.column) if table is not None else None
    if col is not None and col.description:
        tokens += tokenize(col.description)
    for value in doc.values:
        tokens += tokenize(value)
    return tokens

"""Tokenizer, documents, BM25, vector stores and the FK graph."""

from __future__ import annotations

from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.types import ColumnInfo, DocKind, ForeignKey, SchemaInfo, TableInfo
from sqlsage.execution.safe_executor import SafeExecutor
from sqlsage.index.bm25_store import BM25Store
from sqlsage.index.documents import bm25_tokens, build_documents
from sqlsage.index.embeddings import HashingEmbedder
from sqlsage.index.fk_graph import FKGraph, join_sql
from sqlsage.index.tokenize import humanize, identifier_tokens, query_tokens, split_identifier, stem
from sqlsage.index.vector_store import NumpyVectorStore
from sqlsage.schema.introspect import introspect
from sqlsage.schema.sampler import ValueSampler

# -- tokenizer -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("InvoiceLine", ["invoice", "line"]),
        ("invoice_line", ["invoice", "line"]),
        ("customerID", ["customer", "id"]),
        ("HTTPServer2xx", ["http", "server", "2", "xx"]),
        ("unit-price", ["unit", "price"]),
        ("AC/DC", ["ac", "dc"]),
    ],
)
def test_split_identifier(text: str, expected: list[str]) -> None:
    assert split_identifier(text) == expected


@pytest.mark.parametrize(
    ("word", "stemmed"),
    [
        ("customers", "customer"),
        ("categories", "category"),
        ("boxes", "box"),
        ("status", "status"),
        ("address", "address"),
        ("sales", "sale"),
        ("ids", "ids"),
        ("2024", "2024"),
    ],
)
def test_stem(word: str, stemmed: str) -> None:
    assert stem(word) == stemmed


def test_identifier_tokens_include_joined_form() -> None:
    assert identifier_tokens("InvoiceLines") == ["invoice", "line", "invoicelines"]
    assert identifier_tokens("name") == ["name"]


def test_query_tokens_drop_stopwords() -> None:
    assert query_tokens("How many customers are there in Germany?") == ["customer", "germany"]


def test_humanize() -> None:
    assert humanize("InvoiceLine") == "invoice line"


# -- documents -----------------------------------------------------------------


@pytest.fixture
def sampled_store(store_url: str) -> SchemaInfo:
    with SafeExecutor(store_url) as ex:
        return ValueSampler(ex, pii_patterns=["email"]).sample(introspect(ex))


def test_documents_cover_tables_and_columns(sampled_store: SchemaInfo) -> None:
    docs = build_documents(sampled_store)
    tables = [d for d in docs if d.kind is DocKind.TABLE]
    columns = [d for d in docs if d.kind is DocKind.COLUMN]
    assert len(tables) == 4
    assert len(columns) == sum(len(t.columns) for t in sampled_store.tables)
    ids = {d.id for d in docs}
    assert "table:customers" in ids
    assert "column:customers.country" in ids
    country = next(d for d in docs if d.id == "column:customers.country")
    assert "Germany" in country.text
    assert set(country.values) == {"Germany", "Brazil", "China"}
    order_items = next(d for d in docs if d.id == "table:order_items")
    assert "Related to: orders, products." in order_items.text


def test_bm25_tokens_include_values_and_boosted_names(sampled_store: SchemaInfo) -> None:
    doc = next(d for d in build_documents(sampled_store) if d.id == "column:customers.country")
    tokens = bm25_tokens(doc, sampled_store)
    assert "germany" in tokens
    assert tokens.count("country") >= 3


# -- BM25 ----------------------------------------------------------------------


@pytest.fixture
def bm25(sampled_store: SchemaInfo) -> BM25Store:
    store = BM25Store(doc_tokenizer=lambda d: bm25_tokens(d, sampled_store))
    store.build(build_documents(sampled_store))
    return store


def test_bm25_ranks_identifier_match_first(bm25: BM25Store) -> None:
    results = bm25.search("unit price of each product", k=5)
    assert results[0].doc.id == "column:products.unit_price"
    assert all(r.source == "bm25" for r in results)
    assert results == sorted(results, key=lambda r: -r.score)


def test_bm25_matches_values(bm25: BM25Store) -> None:
    results = bm25.search("customers from Germany", k=3)
    assert "column:customers.country" in [r.doc.id for r in results]


def test_bm25_no_match_returns_empty(bm25: BM25Store) -> None:
    assert bm25.search("zebra xylophone", k=5) == []
    assert bm25.search("the of and", k=5) == []


def test_bm25_roundtrip(bm25: BM25Store, tmp_path: Path) -> None:
    bm25.save(tmp_path)
    loaded = BM25Store.load(tmp_path)
    query = "orders status shipped"
    assert [(r.doc.id, round(r.score, 6)) for r in loaded.search(query, 5)] == [
        (r.doc.id, round(r.score, 6)) for r in bm25.search(query, 5)
    ]


# -- embeddings + vector stores ------------------------------------------------


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = HashingEmbedder(dim=64)
    a, b = emb.embed(["customer country", "customer country"])
    assert a == b
    assert sum(x * x for x in a) == pytest.approx(1.0, rel=1e-5)
    assert emb.embed([""])[0] == [0.0] * 64


def test_numpy_vector_store_search_and_roundtrip(sampled_store: SchemaInfo, tmp_path: Path) -> None:
    store = NumpyVectorStore(HashingEmbedder())
    store.build(build_documents(sampled_store))
    results = store.search("product unit price", k=3)
    # The hashing embedder is lexical, not semantic: assert recall, not exact rank.
    assert "column:products.unit_price" in [r.doc.id for r in results]
    assert all(r.doc.table == "products" for r in results[:2])
    assert results[0].source == "dense"
    store.save(tmp_path)
    loaded = NumpyVectorStore.load(tmp_path, HashingEmbedder())
    assert [r.doc.id for r in loaded.search("product unit price", 3)] == [r.doc.id for r in results]


def test_chroma_vector_store(sampled_store: SchemaInfo, tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    from sqlsage.index.vector_store import ChromaVectorStore

    store = ChromaVectorStore(HashingEmbedder(), tmp_path)
    docs = build_documents(sampled_store)
    store.build(docs)
    assert len(store) == len(docs)
    results = store.search("product unit price", k=3)
    assert "column:products.unit_price" in [r.doc.id for r in results]
    # rebuilding replaces rather than duplicates
    store.build(docs)
    assert len(store) == len(docs)
    loaded = ChromaVectorStore.load(tmp_path, HashingEmbedder())
    assert loaded.search("product unit price", 1)[0].doc.table == "products"


# -- FK graph --------------------------------------------------------------------


def test_fk_graph_paths(sampled_store: SchemaInfo) -> None:
    g = FKGraph.from_schema(sampled_store, infer=False)
    assert g.shortest_path("customers", "products") == [
        "customers",
        "orders",
        "order_items",
        "products",
    ]
    assert g.shortest_path("customers", "products", max_hops=2) is None
    assert g.shortest_path("CUSTOMERS", "customers") == ["customers"]
    assert g.shortest_path("customers", "nope") is None
    assert g.neighbors("orders") == ["customers", "order_items"]
    joins = g.joins_between("orders", "customers")
    assert join_sql(joins[0]) == "orders.customer_id = customers.customer_id"
    assert g.connected(["customers", "orders"])
    assert not g.connected(["customers", "products"])


def test_fk_graph_roundtrip(sampled_store: SchemaInfo, tmp_path: Path) -> None:
    g = FKGraph.from_schema(sampled_store)
    g.save(tmp_path)
    loaded = FKGraph.load(tmp_path)
    assert loaded.to_dict() == g.to_dict()
    assert loaded.shortest_path("customers", "products") == g.shortest_path("customers", "products")


def _t(name: str, cols: list[str], pk: list[str], fks: list[ForeignKey] | None = None) -> TableInfo:
    return TableInfo(
        name=name,
        columns=[ColumnInfo(name=c, type="INTEGER", primary_key=c in pk) for c in cols],
        primary_key=pk,
        foreign_keys=fks or [],
    )


def test_fk_inference_when_undeclared() -> None:
    schema = SchemaInfo(
        dialect="sqlite",
        tables=[
            _t("customers", ["customer_id", "name"], ["customer_id"]),
            _t("orders", ["order_id", "customer_id"], ["order_id"]),
            _t("products", ["id", "name"], ["id"]),
            _t("order_lines", ["id", "order_id", "product_id"], ["id"]),
        ],
    )
    g = FKGraph.from_schema(schema)
    assert g.shortest_path("customers", "products") == [
        "customers",
        "orders",
        "order_lines",
        "products",
    ]
    assert all(j["inferred"] for j in g.joins_between("orders", "customers"))
    # rule 2: order_lines.product_id -> products.id
    assert join_sql(g.joins_between("order_lines", "products")[0]) == (
        "order_lines.product_id = products.id"
    )
    # generic "id" columns must not link every table to every other
    assert g.joins_between("customers", "products") == []
    assert g.joins_between("order_lines", "customers") == []
    assert FKGraph.from_schema(schema, infer=False).graph.number_of_edges() == 0


def test_declared_fk_wins_over_inference() -> None:
    schema = SchemaInfo(
        dialect="sqlite",
        tables=[
            _t("customers", ["customer_id"], ["customer_id"]),
            _t(
                "orders",
                ["order_id", "customer_id"],
                ["order_id"],
                [
                    ForeignKey(
                        columns=["customer_id"], ref_table="customers", ref_columns=["customer_id"]
                    )
                ],
            ),
        ],
    )
    joins = FKGraph.from_schema(schema).joins_between("orders", "customers")
    assert len(joins) == 1
    assert joins[0]["inferred"] is False


def test_self_reference_and_multi_fk(chinook_url: str) -> None:
    with SafeExecutor(chinook_url) as ex:
        g = FKGraph.from_schema(introspect(ex))
    assert "Employee" in g.self_references
    assert "Employee" not in g.neighbors("Employee")
    assert g.shortest_path("Customer", "Genre") == [
        "Customer",
        "Invoice",
        "InvoiceLine",
        "Track",
        "Genre",
    ]
    # Customer.SupportRepId -> Employee is a declared FK
    assert g.joins_between("Customer", "Employee")


def test_config_fixture_unchanged() -> None:
    # Guard against tests accidentally mutating shared defaults.
    assert SQLSageConfig().index.vector_backend == "chroma"

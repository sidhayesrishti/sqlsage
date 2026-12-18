"""Phase 3: fusion, value matching, join-path completion, rendering and the linker."""

from __future__ import annotations

from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig, load_config
from sqlsage.core.errors import ConfigError, SQLSageError
from sqlsage.core.interfaces import Retriever
from sqlsage.core.registry import default_registry
from sqlsage.core.types import (
    ColumnInfo,
    DocKind,
    ForeignKey,
    SchemaDocument,
    SchemaInfo,
    ScoredDocument,
    TableInfo,
    ValueMatch,
)
from sqlsage.index.fk_graph import FKGraph
from sqlsage.index.indexer import DefaultIndexer, LoadedIndex
from sqlsage.linking import (
    BM25Retriever,
    DefaultLinker,
    DenseRetriever,
    HybridRetriever,
    SchemaRenderer,
    ValueMatcher,
    complete_join_paths,
    estimate_tokens,
    reciprocal_rank_fusion,
    score_tables,
)
from sqlsage.linking.render import Detail

# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------


def tdoc(table: str) -> SchemaDocument:
    return SchemaDocument(
        id=SchemaDocument.table_id(table), kind=DocKind.TABLE, table=table, text=table
    )


def cdoc(table: str, column: str, values: list[str] | None = None) -> SchemaDocument:
    return SchemaDocument(
        id=SchemaDocument.column_id(table, column),
        kind=DocKind.COLUMN,
        table=table,
        column=column,
        text=f"{table} {column}",
        values=values or [],
    )


def ranked(*docs: SchemaDocument, source: str = "x") -> list[ScoredDocument]:
    return [ScoredDocument(doc=d, score=1.0 / (i + 1), source=source) for i, d in enumerate(docs)]


class FixedRetriever(Retriever):
    """Returns a fixed ranking of document ids, for deterministic linker tests."""

    def __init__(self, index: LoadedIndex, ids: list[str]) -> None:
        by_id = {d.id: d for d in index.documents}
        self.docs = [by_id[i] for i in ids]
        self.calls: list[str] = []

    def retrieve(self, question: str, k: int) -> list[ScoredDocument]:
        self.calls.append(question)
        return ranked(*self.docs[:k], source="fixed")


@pytest.fixture(scope="module")
def chinook_setup(
    chinook_db: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[SQLSageConfig, str, LoadedIndex]:
    cfg = SQLSageConfig()
    cfg.index.dir = str(tmp_path_factory.mktemp("link-index"))
    cfg.embedding.provider = "hashing"
    cfg.index.vector_backend = "numpy"
    url = f"sqlite:///{chinook_db}"
    with DefaultIndexer(url, cfg) as indexer:
        indexer.index()
        return cfg, url, indexer.load()


@pytest.fixture
def chinook_index(chinook_setup: tuple[SQLSageConfig, str, LoadedIndex]) -> LoadedIndex:
    return chinook_setup[2]


def linker_with(index: LoadedIndex, ids: list[str], **retrieval: object) -> DefaultLinker:
    cfg = SQLSageConfig().retrieval.model_copy(update=retrieval)
    return DefaultLinker(index, cfg, retriever=FixedRetriever(index, ids))


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------


def test_rrf_rewards_agreement_over_a_single_top_rank() -> None:
    a, b, c = tdoc("a"), tdoc("b"), tdoc("c")
    fused = reciprocal_rank_fusion([ranked(a, b, c), ranked(c, b, a)], k=60)
    # b is 2nd in both lists; a and c are 1st in one and 3rd in the other.
    assert {d.doc.id for d in fused[:2]} == {"table:a", "table:c"}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].doc.id == "table:b"
    assert fused[2].score == pytest.approx(2 / 62)
    assert all(d.source == "rrf" for d in fused)


def test_rrf_both_lists_beats_one() -> None:
    a, b, c = tdoc("a"), tdoc("b"), tdoc("c")
    fused = reciprocal_rank_fusion([ranked(a, c), ranked(b, c)], k=60)
    assert fused[0].doc.id == "table:c"


def test_rrf_weights_and_zero_weight() -> None:
    a, b = tdoc("a"), tdoc("b")
    fused = reciprocal_rank_fusion([ranked(a), ranked(b)], weights=[1.0, 3.0])
    assert [d.doc.id for d in fused] == ["table:b", "table:a"]
    only_first = reciprocal_rank_fusion([ranked(a), ranked(b)], weights=[1.0, 0.0])
    assert [d.doc.id for d in only_first] == ["table:a"]


def test_rrf_duplicates_ties_and_limit() -> None:
    a, b = tdoc("a"), tdoc("b")
    fused = reciprocal_rank_fusion([ranked(a, a, b)])
    assert [d.doc.id for d in fused] == ["table:a", "table:b"]
    assert fused[1].score == pytest.approx(1 / 62)  # duplicate did not take rank 2
    # Exact tie: same best rank in different lists -> broken by id.
    tie = reciprocal_rank_fusion([ranked(b), ranked(a)])
    assert [d.doc.id for d in tie] == ["table:a", "table:b"]
    assert len(reciprocal_rank_fusion([ranked(a, b)], limit=1)) == 1
    assert reciprocal_rank_fusion([]) == []


@pytest.mark.parametrize(
    ("kwargs", "match"), [({"k": 0}, "positive"), ({"weights": [1.0]}, "weights")]
)
def test_rrf_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        reciprocal_rank_fusion([ranked(tdoc("a")), ranked(tdoc("b"))], **kwargs)


def test_score_tables_damps_support_from_many_weak_columns() -> None:
    items = [
        ScoredDocument(doc=tdoc("strong"), score=1.0, source="rrf"),
        *[ScoredDocument(doc=cdoc("wide", f"c{i}"), score=0.4, source="rrf") for i in range(10)],
    ]
    scores = dict(score_tables(items))
    assert scores["strong"] == pytest.approx(1.0)
    assert scores["wide"] == pytest.approx(0.4 + 0.3 * 0.8)  # best + 0.3 * next two
    assert next(iter(dict(score_tables(items)))) == "strong"


def test_score_tables_tie_keeps_first_seen_order() -> None:
    items = [
        ScoredDocument(doc=tdoc("b"), score=0.5, source="rrf"),
        ScoredDocument(doc=tdoc("a"), score=0.5, source="rrf"),
    ]
    assert [t for t, _ in score_tables(items)] == ["b", "a"]


# ---------------------------------------------------------------------------
# value matching
# ---------------------------------------------------------------------------


@pytest.fixture
def matcher() -> ValueMatcher:
    return ValueMatcher(
        [
            tdoc("Genre"),
            cdoc("Genre", "Name", ["Rock", "Rock And Roll", "Jazz", "Pop", "R&B/Soul"]),
            cdoc("Customer", "Country", ["USA", "Germany", "Brazil", "United Kingdom"]),
            cdoc("Invoice", "BillingCountry", ["USA", "Germany"]),
            cdoc("Artist", "Name", ["AC/DC", "The Who", "Queen"]),
            cdoc("Album", "Title", ["City", "1999", "Up", "The"]),
            cdoc("Customer", "City", ["Paris"]),
        ]
    )


def test_value_match_case_insensitive_returns_stored_spelling(matcher: ValueMatcher) -> None:
    matches = matcher.match("how many customers are from usa?")
    assert {(m.column_ref, m.value) for m in matches} == {
        ("Customer.Country", "USA"),
        ("Invoice.BillingCountry", "USA"),
    }
    assert all(m.exact and m.matched_text == "usa" for m in matches)


def test_value_match_prefers_longer_phrases(matcher: ValueMatcher) -> None:
    matches = matcher.match("Rock and roll tracks")
    assert [m.value for m in matches] == ["Rock And Roll", "Rock"]
    assert matches[0].score == 3.0
    assert matches[0].matched_text == "Rock and roll"


def test_value_match_handles_punctuation_and_plurals(matcher: ValueMatcher) -> None:
    assert [m.value for m in matcher.match("albums by ac/dc")] == ["AC/DC"]
    assert [m.value for m in matcher.match("albums by AC DC")] == ["AC/DC"]
    assert [m.value for m in matcher.match("rock songs")] == ["Rock"]
    assert [m.value for m in matcher.match("customers in the united kingdom")] == ["United Kingdom"]


def test_value_match_skips_noise_values(matcher: ValueMatcher) -> None:
    # "1999" is numeric, "Up" is too short, "The" is a stopword.
    assert matcher.match("the top 1999 albums that go up") == []
    assert matcher.match("") == []


def test_value_made_of_schema_words_needs_quotes(matcher: ValueMatcher) -> None:
    # "city" is a column-name word: the question is about the column, not the album.
    assert matcher.match("average total by billing city") == []
    quoted = matcher.match("the album called 'City'")
    assert [(m.column_ref, m.value) for m in quoted] == [("Album.Title", "City")]
    # A real value that only looks similar is unaffected.
    assert [m.value for m in matcher.match("customers in Paris")] == ["Paris"]


def test_value_match_fuzzy(matcher: ValueMatcher) -> None:
    fuzzy = matcher.match("customers from Brazill")
    assert [(m.value, m.exact) for m in fuzzy] == [("Brazil", False)]
    assert 0 < fuzzy[0].score < 1  # always below an exact single-token match
    strict = ValueMatcher(matcher_docs(), fuzzy=False)
    assert strict.match("customers from Brazill") == []


def matcher_docs() -> list[SchemaDocument]:
    return [cdoc("Customer", "Country", ["Brazil"])]


def test_value_match_limit_and_size(matcher: ValueMatcher) -> None:
    # Numeric ("1999"), short ("Up") and all-stopword ("The", "The Who") values are not
    # indexed; "The Who" is the price of that rule.
    assert matcher.size == 15
    assert matcher.match("songs by the who") == []
    capped = ValueMatcher([cdoc("T", "c", [f"value{i}" for i in "abcdef"])], max_matches=2)
    assert len(capped.match("valuea valueb valuec")) == 2


# ---------------------------------------------------------------------------
# join-path completion
# ---------------------------------------------------------------------------


def test_join_paths_add_bridges(chinook_index: LoadedIndex) -> None:
    plan = complete_join_paths(chinook_index.graph, ["Customer", "Genre"], max_hops=4)
    assert plan.tables[:2] == ["Customer", "Genre"]
    assert set(plan.bridges) == {"Invoice", "InvoiceLine", "Track"}
    assert plan.disconnected == []
    assert chinook_index.graph.connected(plan.tables)


def test_join_paths_selected_table_on_path_is_not_a_bridge(chinook_index: LoadedIndex) -> None:
    plan = complete_join_paths(chinook_index.graph, ["Customer", "Genre", "Invoice"], max_hops=4)
    assert "Invoice" not in plan.bridges
    assert set(plan.bridges) == {"InvoiceLine", "Track"}


def test_join_paths_trivial_and_adjacent(chinook_index: LoadedIndex) -> None:
    graph = chinook_index.graph
    assert complete_join_paths(graph, [], max_hops=3).tables == []
    assert complete_join_paths(graph, ["track", "Track"], max_hops=3).tables == ["Track"]
    plan = complete_join_paths(graph, ["Track", "Album"], max_hops=3)
    assert plan.tables == ["Track", "Album"]
    assert plan.bridges == []


def test_join_paths_respect_max_hops(chinook_index: LoadedIndex) -> None:
    plan = complete_join_paths(chinook_index.graph, ["Customer", "Genre"], max_hops=2)
    assert plan.bridges == []
    assert plan.disconnected == ["Genre"]
    assert plan.tables == ["Customer", "Genre"]


def test_join_paths_reconnect_through_later_table(chinook_index: LoadedIndex) -> None:
    # Genre is 4 hops from Customer (too far), but Track connects both within 2.
    plan = complete_join_paths(
        chinook_index.graph, ["Customer", "Genre", "InvoiceLine"], max_hops=2
    )
    assert plan.disconnected == []
    assert chinook_index.graph.connected(plan.tables)


def test_join_paths_are_deterministic(chinook_index: LoadedIndex) -> None:
    plans = {
        tuple(complete_join_paths(chinook_index.graph, ["Artist", "Genre"], max_hops=3).tables)
        for _ in range(5)
    }
    assert len(plans) == 1


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def store_tables() -> list[TableInfo]:
    customers = TableInfo(
        name="customers",
        primary_key=["customer_id"],
        columns=[
            ColumnInfo(name="customer_id", type="INTEGER", primary_key=True, sample_values=["1"]),
            ColumnInfo(name="first_name", type="TEXT", sample_values=["Ana", "O'Brien"]),
            ColumnInfo(name="country", type="TEXT", sample_values=["Germany", "Brazil"]),
            ColumnInfo(name="age", type="INTEGER", sample_values=["31", "45"]),
            ColumnInfo(name="notes", type="TEXT", description="Free-form CRM notes"),
        ],
    )
    orders = TableInfo(
        name="orders",
        primary_key=["order_id"],
        columns=[
            ColumnInfo(name="order_id", type="INTEGER", primary_key=True),
            ColumnInfo(name="customer_id", type="INTEGER", sample_values=["1", "2"]),
            ColumnInfo(name="status", type="TEXT", sample_values=["shipped", "pending"]),
            ColumnInfo(name="order", type="TEXT"),
        ],
        foreign_keys=[
            ForeignKey(columns=["customer_id"], ref_table="customers", ref_columns=["customer_id"])
        ],
    )
    items = TableInfo(
        name="order items",
        primary_key=["order_id", "line"],
        columns=[
            ColumnInfo(name="order_id", type="INTEGER", primary_key=True),
            ColumnInfo(name="line", type="INTEGER", primary_key=True),
            ColumnInfo(name="qty", type="INTEGER", sample_values=["1"]),
        ],
        foreign_keys=[
            ForeignKey(columns=["order_id"], ref_table="orders", ref_columns=["order_id"])
        ],
    )
    return [customers, orders, items]


def test_render_ddl_format() -> None:
    customers, orders, items = store_tables()
    out = SchemaRenderer().render([customers, orders, items])
    assert out.fits
    ddl = out.ddl
    assert "CREATE TABLE customers (\n  customer_id INTEGER PRIMARY KEY," in ddl
    assert "customer_id INTEGER REFERENCES customers(customer_id)," in ddl
    assert "first_name TEXT,  -- e.g. 'Ana', 'O''Brien'" in ddl  # quotes escaped
    assert "age INTEGER,  -- e.g. 31, 45" in ddl  # numeric literals unquoted
    assert "notes TEXT  -- Free-form CRM notes\n);" in ddl  # description, no trailing comma
    assert '"order" TEXT' in ddl  # reserved word quoted
    assert 'CREATE TABLE "order items" (' in ddl
    assert "PRIMARY KEY (order_id, line)" in ddl
    assert "REFERENCES orders(order_id)" in ddl
    # Key columns never carry samples.
    assert "customer_id INTEGER PRIMARY KEY,\n" in ddl
    assert "-- e.g. 1, 2" not in ddl
    assert out.token_estimate == estimate_tokens(ddl)
    assert all(c.known_values == [] for t in out.tables for c in t.columns)


def test_render_references_only_within_subset() -> None:
    _, orders, _ = store_tables()
    ddl = SchemaRenderer().render([orders]).ddl
    assert "REFERENCES" not in ddl
    assert "customer_id INTEGER,\n" in ddl  # still a key column: no samples


def test_render_value_matches_listed_first() -> None:
    customers = store_tables()[0]
    match = ValueMatch(
        table="customers", column="country", value="Germany", matched_text="germany", score=1
    )
    ddl = SchemaRenderer().render([customers], value_matches=[match]).ddl
    assert "country TEXT,  -- question value: 'Germany'; e.g. 'Brazil'" in ddl


def test_render_budget_degrades_progressively() -> None:
    tables = store_tables()
    renderer = SchemaRenderer()
    full = renderer.render(tables)

    # Level 1: samples kept only on the linked column.
    keep = {"customers": {"country"}}
    no_samples = renderer._render_all(tables, [Detail.KEY_SAMPLES] * 3, keep, {})
    out = renderer.render(tables, keep=keep, budget=no_samples.token_estimate)
    assert out.fits
    assert out.pruned_tables == []
    assert "'Germany'" in out.ddl
    assert "'Ana'" not in out.ddl
    assert out.token_estimate < full.token_estimate

    # Level 2: least relevant tables are pruned first, kept/key columns survive.
    customers, orders, items = tables
    reordered = [orders, items, customers]  # customers is now the least relevant
    levels = [Detail.KEY_SAMPLES, Detail.KEY_SAMPLES, Detail.PRUNED]
    last_pruned = renderer._render_all(reordered, levels, keep, {})
    unpruned = renderer._render_all(reordered, [Detail.KEY_SAMPLES] * 3, keep, {})
    assert last_pruned.token_estimate < unpruned.token_estimate
    tight = renderer.render(reordered, keep=keep, budget=last_pruned.token_estimate)
    assert tight.fits
    assert tight.pruned_tables == ["customers"]
    assert "  -- other columns: first_name, age, notes" in tight.ddl
    assert "country TEXT  -- e.g. 'Germany', 'Brazil'" in tight.ddl  # kept column survives
    assert "status TEXT" in tight.ddl  # more relevant tables untouched

    impossible = renderer.render(tables, keep=keep, budget=10)
    assert not impossible.fits
    assert set(impossible.pruned_tables) == {"customers", "orders", "order items"}
    customers_shown = impossible.tables[0]
    assert [c.name for c in customers_shown.columns] == ["customer_id", "country"]
    assert "-- other columns: first_name, age, notes" in impossible.ddl
    assert "status" not in [c.name for c in impossible.tables[1].columns]


def test_render_quoting_rules() -> None:
    sqlite = SchemaRenderer(dialect="sqlite")
    pg = SchemaRenderer(dialect="postgres")
    assert sqlite.quote("CustomerId") == "CustomerId"
    assert pg.quote("CustomerId") == '"CustomerId"'
    assert pg.quote("customer_id") == "customer_id"
    assert sqlite.quote("group") == '"group"'
    assert sqlite.quote('we"ird') == '"we""ird"'


def test_render_inferred_join_hints() -> None:
    schema = SchemaInfo(
        dialect="sqlite",
        tables=[
            TableInfo(
                name="customers",
                primary_key=["customer_id"],
                columns=[ColumnInfo(name="customer_id", type="INTEGER", primary_key=True)],
            ),
            TableInfo(
                name="orders",
                primary_key=["order_id"],
                columns=[
                    ColumnInfo(name="order_id", type="INTEGER", primary_key=True),
                    ColumnInfo(name="customer_id", type="INTEGER", sample_values=["7"]),
                    ColumnInfo(name="memo", type="TEXT"),
                ],
            ),
        ],
    )
    graph = FKGraph.from_schema(schema)
    renderer = SchemaRenderer(graph)
    out = renderer.render(schema.tables)
    hint = (
        "-- Inferred joins (no declared foreign key):\n"
        "--   orders.customer_id = customers.customer_id"
    )
    assert hint in out.ddl
    # The inferred join column is a key: kept when pruning, never sampled.
    assert "  customer_id INTEGER,\n" in out.ddl  # no "-- e.g. 7"
    pruned = renderer.render(schema.tables, budget=1)
    orders_block = pruned.ddl.split("CREATE TABLE orders")[1]
    assert "customer_id INTEGER" in orders_block
    assert "-- other columns: memo" in orders_block


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("x" * 35) == 10


# ---------------------------------------------------------------------------
# retrievers
# ---------------------------------------------------------------------------


def test_bm25_dense_hybrid_retrievers(chinook_index: LoadedIndex) -> None:
    question = "longest tracks in the Jazz genre"
    bm25 = BM25Retriever(chinook_index).retrieve(question, 10)
    dense = DenseRetriever(chinook_index).retrieve(question, 10)
    hybrid = HybridRetriever(chinook_index).retrieve(question, 10)
    assert bm25
    assert all(d.source == "bm25" for d in bm25)
    assert len(dense) == 10
    assert all(d.source == "dense" for d in dense)
    assert len(hybrid) == 10
    assert all(d.source == "rrf" for d in hybrid)
    assert "column:Genre.Name" in {d.doc.id for d in bm25}  # via the value "Jazz"
    assert {d.doc.table for d in hybrid[:5]} & {"Track", "Genre"}
    assert DenseRetriever(chinook_index).retrieve("   ", 5) == []


def test_dense_retrieval_needs_vectors(chinook_index: LoadedIndex) -> None:
    lexical = LoadedIndex(
        schema=chinook_index.schema,
        documents=chinook_index.documents,
        bm25=chinook_index.bm25,
        vectors=None,
        graph=chinook_index.graph,
        manifest=chinook_index.manifest,
    )
    with pytest.raises(SQLSageError, match="vector index"):
        DenseRetriever(lexical)
    with pytest.raises(SQLSageError, match="vector index"):
        HybridRetriever(lexical)
    assert BM25Retriever(lexical).retrieve("genre", 3)


def test_retrievers_via_registry(chinook_index: LoadedIndex) -> None:
    reg = default_registry()
    assert {"bm25", "dense", "hybrid"} <= set(reg.names("retriever"))
    hybrid = reg.create("retriever", "hybrid", SQLSageConfig(), index=chinook_index)
    assert isinstance(hybrid, HybridRetriever)
    with pytest.raises(SQLSageError, match="loaded schema index"):
        reg.create("retriever", "bm25", SQLSageConfig())


# ---------------------------------------------------------------------------
# linker
# ---------------------------------------------------------------------------


def test_link_end_to_end_with_value_matches(
    chinook_setup: tuple[SQLSageConfig, str, LoadedIndex],
) -> None:
    cfg, url, _ = chinook_setup
    linker = DefaultLinker.from_config(cfg, db_url=url)
    subset = linker.link("Which customers in Germany bought Jazz tracks?")
    assert {"Customer", "Genre", "Track"} <= set(subset.table_names)
    assert linker.graph.connected(subset.table_names)
    values = {(m.column_ref, m.value) for m in subset.value_matches}
    assert ("Genre.Name", "Jazz") in values
    assert ("Customer.Country", "Germany") in values
    assert "question value: 'Jazz'" in subset.ddl
    assert subset.token_estimate <= cfg.retrieval.token_budget
    assert not subset.is_full_schema
    assert list(subset.table_scores) == [t for t in subset.table_names if t in subset.table_scores]


def test_link_adds_bridge_tables(chinook_index: LoadedIndex) -> None:
    linker = linker_with(
        chinook_index, ["table:Customer", "table:Genre"], max_tables=2, max_join_hops=4
    )
    subset = linker.link("customers who like a genre")
    assert subset.table_names[:2] == ["Customer", "Genre"]
    assert set(subset.bridge_tables) == {"Invoice", "InvoiceLine", "Track"}
    assert set(subset.table_scores) == {"Customer", "Genre"}
    assert "REFERENCES Customer(CustomerId)" in subset.ddl


def test_link_without_join_completion(chinook_index: LoadedIndex) -> None:
    linker = linker_with(
        chinook_index, ["table:Customer", "table:Genre"], max_tables=2, join_path_completion=False
    )
    subset = linker.link("customers who like a genre")
    assert subset.table_names == ["Customer", "Genre"]
    assert subset.bridge_tables == []


def test_value_boost_promotes_matched_table(chinook_index: LoadedIndex) -> None:
    ids = ["table:Customer", "table:Employee", "table:Invoice", "table:Track"]
    with_values = linker_with(chinook_index, ids, max_tables=2).link("tracks in Jazz")
    assert "Genre" in with_values.table_names
    assert with_values.table_names[0] == "Genre"
    without = linker_with(chinook_index, ids, max_tables=2, value_matching=False).link(
        "tracks in Jazz"
    )
    assert "Genre" not in without.table_scores
    assert without.value_matches == []


def test_link_drops_least_relevant_tables_to_fit_budget(chinook_index: LoadedIndex) -> None:
    ids = ["table:Track", "table:Album", "table:Artist", "table:Genre", "table:MediaType"]
    roomy = linker_with(chinook_index, ids).link("q")
    tight = linker_with(chinook_index, ids, token_budget=60).link("q")
    assert len(tight.table_names) < len(roomy.table_names)
    assert tight.table_names[0] == "Track"  # the best table is never dropped
    assert tight.pruned_tables


def test_link_falls_back_to_full_schema(chinook_index: LoadedIndex) -> None:
    nothing = linker_with(chinook_index, [])
    subset = nothing.link("zzz")
    assert subset.is_full_schema
    assert len(subset.tables) == len(chinook_index.schema.tables)


def test_full_strategy_and_full_schema(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Track"], strategy="full")
    subset = linker.link("anything")
    assert subset.is_full_schema
    assert linker.retriever.calls == []  # type: ignore[union-attr]
    full = linker.full_schema()
    assert full.table_names == [t.name for t in chinook_index.schema.tables]
    assert full.pruned_tables == []
    full.tables.clear()  # callers get a copy, not the cached object
    assert linker.full_schema().tables


def test_widen_adds_missing_table_by_name_or_plural(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Track"], max_tables=1)
    subset = linker.link("q")
    assert subset.table_names == ["Track"]
    assert "Genre" in linker.widen(subset, ["Genre"]).table_names
    assert "Genre" in linker.widen(subset, ['"genres"']).table_names
    assert "InvoiceLine" in linker.widen(subset, ["invoice_lines"]).table_names


def test_widen_restores_pruned_column(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Track", "table:Album"], token_budget=60)
    subset = linker.link("q")
    track = next(t for t in subset.tables if t.name == "Track")
    assert "Composer" not in {c.name for c in track.columns}
    widened = linker.widen(subset, ["Track.Composer"])
    assert "Composer TEXT" in widened.ddl or "Composer NVARCHAR(220)" in widened.ddl
    assert "Track.Composer" in widened.linked_columns
    assert set(subset.table_names) <= set(widened.table_names)  # never trimmed back


def test_widen_bare_column_adds_owner_table(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Customer"], max_tables=1)
    subset = linker.link("q")
    widened = linker.widen(subset, ["Milliseconds"])
    assert "Track" in widened.table_names
    assert "Track.Milliseconds" in widened.linked_columns
    # Alias-qualified identifiers fall back to the bare column name.
    assert "Track" in linker.widen(subset, ["t1.Milliseconds"]).table_names


def test_widen_unknown_identifier_uses_search(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Customer"], max_tables=1)
    subset = linker.link("q")
    linker.retriever = BM25Retriever(chinook_index)  # search runs through the retriever
    widened = linker.widen(subset, ["Genres_list"])
    assert "Genre" in widened.table_names


def test_widen_with_nothing_resolvable_adds_neighbours(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Genre"], max_tables=1)
    subset = linker.link("q")
    widened = linker.widen(subset, [])
    assert "Track" in widened.table_names
    assert len(widened.table_names) <= len(subset.table_names) + 2


def test_linker_from_config_bm25_loads_without_vectors(
    chinook_setup: tuple[SQLSageConfig, str, LoadedIndex],
) -> None:
    cfg, url, _ = chinook_setup
    bm25_cfg = cfg.with_overrides({"retrieval.strategy": "bm25"})
    linker = DefaultLinker.from_config(bm25_cfg, db_url=url)
    assert isinstance(linker.retriever, BM25Retriever)
    assert linker.index.vectors is None
    assert "Genre" in linker.link("tracks of the Jazz genre").table_names
    full = DefaultLinker.from_config(cfg.with_overrides({"retrieval.strategy": "full"}), db_url=url)
    assert full.retriever is None
    assert full.link("x").is_full_schema


def test_linker_from_registry_and_errors(
    chinook_setup: tuple[SQLSageConfig, str, LoadedIndex],
) -> None:
    cfg, _, index = chinook_setup
    linker = default_registry().create("linker", "default", cfg, index=index)
    assert isinstance(linker, DefaultLinker)
    assert isinstance(linker.retriever, HybridRetriever)
    with pytest.raises(SQLSageError, match="index"):
        DefaultLinker.from_config(SQLSageConfig())


def test_unknown_strategy_lists_choices(tmp_path: Path, clean_env: None) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("retrieval:\n  strategy: magic\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"magic.*full, bm25, dense, hybrid"):
        load_config(path)


def test_widen_table_used_as_column_adds_nothing_when_present(chinook_index: LoadedIndex) -> None:
    linker = linker_with(chinook_index, ["table:Track", "table:Genre"], max_tables=2)
    subset = linker.link("q")
    # "Track.Genre": the model used the Genre table as a column; Genre is already shown.
    widened = linker.widen(subset, ["Track.Genre"])
    assert widened.table_names == subset.table_names
    # Not shown yet: the table is added.
    only_track = linker_with(chinook_index, ["table:Track"], max_tables=1).link("q")
    assert "Genre" in linker.widen(only_track, ["Track.Genre"]).table_names

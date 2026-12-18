"""Schema introspection and value sampling."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlsage.core.config import IndexConfig
from sqlsage.execution.safe_executor import SafeExecutor
from sqlsage.schema.introspect import introspect
from sqlsage.schema.sampler import PIIDetector, ValueSampler


@pytest.fixture
def executor(store_url: str) -> SafeExecutor:
    ex = SafeExecutor(store_url)
    yield ex
    ex.close()


def _sampler(ex: SafeExecutor, **kwargs: object) -> ValueSampler:
    cfg = IndexConfig()
    params: dict[str, object] = {
        "samples_per_column": cfg.samples_per_column,
        "max_cardinality": cfg.max_sample_cardinality,
        "max_value_length": cfg.max_value_length,
        "pii_patterns": cfg.pii_patterns,
    }
    params.update(kwargs)
    return ValueSampler(ex, **params)  # type: ignore[arg-type]


# -- introspection ---------------------------------------------------------------


def test_tables_columns_and_types(executor: SafeExecutor) -> None:
    schema = introspect(executor)
    assert schema.dialect == "sqlite"
    assert [t.name for t in schema.tables] == ["customers", "order_items", "orders", "products"]
    customers = schema.table("customers")
    assert customers is not None
    assert [c.name for c in customers.columns] == ["customer_id", "first_name", "email", "country"]
    assert customers.primary_key == ["customer_id"]
    first = customers.column("first_name")
    assert first is not None
    assert first.type == "TEXT"
    assert first.nullable is False
    products = schema.table("products")
    assert products is not None
    assert products.column("unit_price").type.startswith("NUMERIC")  # type: ignore[union-attr]


def test_composite_primary_key_and_foreign_keys(executor: SafeExecutor) -> None:
    schema = introspect(executor)
    items = schema.table("order_items")
    assert items is not None
    assert items.primary_key == ["order_id", "product_id"]
    assert {c.name for c in items.columns if c.primary_key} == {"order_id", "product_id"}
    fks = {(tuple(fk.columns), fk.ref_table, tuple(fk.ref_columns)) for fk in items.foreign_keys}
    assert fks == {
        (("order_id",), "orders", ("order_id",)),
        (("product_id",), "products", ("product_id",)),
    }


def test_views_are_included_without_keys(tmp_path: Path) -> None:
    from tests.conftest import make_store_db

    db = make_store_db(tmp_path / "v.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE VIEW german_customers AS SELECT * FROM customers WHERE country='Germany'")
    conn.commit()
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        schema = introspect(ex)
        view = schema.table("german_customers")
        assert view is not None
        assert view.is_view
        assert view.foreign_keys == []
        assert introspect(ex, include_views=False).table("german_customers") is None


def test_untyped_sqlite_column(tmp_path: Path) -> None:
    db = tmp_path / "untyped.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (a, b INTEGER)")
    conn.commit()
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        table = introspect(ex).table("t")
    assert table is not None
    assert table.column("a").type == "ANY"  # type: ignore[union-attr]


def test_reference_without_columns_resolves_to_pk(tmp_path: Path) -> None:
    db = tmp_path / "implicit.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE parent (pid INTEGER PRIMARY KEY);"
        "CREATE TABLE child (id INTEGER PRIMARY KEY, parent_ref INTEGER REFERENCES parent);"
    )
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        child = introspect(ex).table("child")
    assert child is not None
    assert child.foreign_keys[0].ref_columns == ["pid"]


def test_hash_is_stable_across_runs(executor: SafeExecutor) -> None:
    assert introspect(executor).structure_hash() == introspect(executor).structure_hash()


def test_chinook_introspection(chinook_url: str) -> None:
    with SafeExecutor(chinook_url) as ex:
        schema = introspect(ex)
    assert len(schema.tables) == 11
    track = schema.table("Track")
    assert track is not None
    assert {fk.ref_table for fk in track.foreign_keys} == {"Album", "MediaType", "Genre"}
    employee = schema.table("Employee")
    assert employee is not None
    assert any(fk.ref_table == "Employee" for fk in employee.foreign_keys)  # self-reference


# -- sampling ----------------------------------------------------------------------


def test_samples_ordered_by_frequency(executor: SafeExecutor) -> None:
    schema = _sampler(executor).sample(introspect(executor))
    country = schema.table("customers").column("country")  # type: ignore[union-attr]
    assert country is not None
    assert country.sample_values[0] == "Germany"  # 2 customers; others have 1
    assert set(country.known_values) == {"Germany", "Brazil", "China"}
    assert country.sampling_skipped is None


def test_row_counts(executor: SafeExecutor) -> None:
    schema = _sampler(executor).sample(introspect(executor))
    counts = {t.name: t.row_count for t in schema.tables}
    assert counts == {"customers": 4, "order_items": 5, "orders": 4, "products": 3}


def test_pii_columns_are_never_sampled(executor: SafeExecutor) -> None:
    schema = _sampler(executor).sample(introspect(executor))
    email = schema.table("customers").column("email")  # type: ignore[union-attr]
    assert email is not None
    assert email.sampling_skipped == "pii"
    assert email.sample_values == []
    assert email.known_values == []


def test_high_cardinality_skipped(executor: SafeExecutor) -> None:
    schema = _sampler(executor, max_cardinality=3).sample(introspect(executor))
    customers = schema.table("customers")
    assert customers is not None
    assert customers.column("first_name").sampling_skipped == "high_cardinality"  # type: ignore[union-attr]
    # exactly at the threshold is still sampled
    assert customers.column("country").known_values  # type: ignore[union-attr]


def test_samples_per_column_limits_prompt_values_not_known_values(
    executor: SafeExecutor,
) -> None:
    schema = _sampler(executor, samples_per_column=1).sample(introspect(executor))
    country = schema.table("customers").column("country")  # type: ignore[union-attr]
    assert country is not None
    assert len(country.sample_values) == 1
    assert len(country.known_values) == 3


def test_numeric_values_rendered_cleanly(executor: SafeExecutor) -> None:
    schema = _sampler(executor).sample(introspect(executor))
    price = schema.table("products").column("unit_price")  # type: ignore[union-attr]
    assert price is not None
    assert "1200" in price.known_values


def test_long_text_and_binary_skipped(tmp_path: Path) -> None:
    db = tmp_path / "long.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT, blob_col BLOB)")
    conn.executemany(
        "INSERT INTO notes (body, blob_col) VALUES (?, ?)",
        [("x" * 200 + str(i), b"\x00") for i in range(5)],
    )
    conn.commit()
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        notes = _sampler(ex).sample(introspect(ex)).table("notes")
    assert notes is not None
    assert notes.column("body").sampling_skipped == "long_text"  # type: ignore[union-attr]
    assert notes.column("blob_col").sampling_skipped == "binary"  # type: ignore[union-attr]


def test_empty_table_and_all_null(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE empty_t (a TEXT); CREATE TABLE nulls (a TEXT);"
        "INSERT INTO nulls VALUES (NULL);"
    )
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        schema = _sampler(ex).sample(introspect(ex))
    assert schema.table("empty_t").columns[0].sampling_skipped == "empty_table"  # type: ignore[union-attr]
    assert schema.table("nulls").columns[0].sampling_skipped == "all_null"  # type: ignore[union-attr]


def test_sampling_does_not_mutate_input(executor: SafeExecutor) -> None:
    original = introspect(executor)
    _sampler(executor).sample(original)
    assert all(not c.sample_values for t in original.tables for c in t.columns)


def test_sampling_disabled(executor: SafeExecutor) -> None:
    schema = _sampler(executor, samples_per_column=0).sample(introspect(executor))
    assert all(c.sampling_skipped == "disabled" for t in schema.tables for c in t.columns)


def test_identifiers_are_quoted(tmp_path: Path) -> None:
    db = tmp_path / "quoted.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        'CREATE TABLE "order" ("group" TEXT, "Mixed Case" TEXT);'
        "INSERT INTO \"order\" VALUES ('a', 'b');"
    )
    conn.close()
    with SafeExecutor(f"sqlite:///{db.as_posix()}") as ex:
        table = _sampler(ex).sample(introspect(ex)).table("order")
    assert table is not None
    assert table.row_count == 1
    assert [c.known_values for c in table.columns] == [["a"], ["b"]]


@pytest.mark.parametrize(
    ("name", "is_pii"),
    [
        ("email", True),
        ("EmailAddress", True),
        ("customer_email", True),
        ("Phone", True),
        ("BillingAddress", True),
        ("password_hash", True),
        ("BirthDate", True),
        ("ip_address", True),
        ("ip", True),
        ("Country", False),
        ("City", False),
        ("ship_date", False),
        ("Title", False),
        ("description", False),
        ("zip_code", False),
    ],
)
def test_pii_detector(name: str, is_pii: bool) -> None:
    assert PIIDetector(IndexConfig().pii_patterns).is_pii(name) is is_pii


def test_invalid_pii_pattern() -> None:
    with pytest.raises(ValueError, match="Invalid PII pattern"):
        PIIDetector(["("])

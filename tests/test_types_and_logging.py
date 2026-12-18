from __future__ import annotations

import json
import logging

import pytest

from sqlsage.core.logging import configure_logging, get_logger
from sqlsage.core.types import (
    Attempt,
    ColumnInfo,
    ForeignKey,
    QueryResult,
    SchemaInfo,
    TableInfo,
)


def _schema(**overrides: object) -> SchemaInfo:
    customers = TableInfo(
        name="customers",
        columns=[
            ColumnInfo(name="id", type="INTEGER", primary_key=True, nullable=False),
            ColumnInfo(name="country", type="TEXT", sample_values=["Germany"]),
        ],
        primary_key=["id"],
    )
    orders = TableInfo(
        name="orders",
        columns=[
            ColumnInfo(name="id", type="INTEGER", primary_key=True),
            ColumnInfo(name="customer_id", type="INTEGER"),
        ],
        primary_key=["id"],
        foreign_keys=[
            ForeignKey(columns=["customer_id"], ref_table="customers", ref_columns=["id"])
        ],
    )
    tables = overrides.get("tables", [customers, orders])
    return SchemaInfo(dialect="sqlite", tables=tables)  # type: ignore[arg-type]


def test_structure_hash_is_order_insensitive() -> None:
    a = _schema()
    b = _schema(tables=list(reversed(a.tables)))
    assert a.structure_hash() == b.structure_hash()


def test_structure_hash_ignores_samples_and_descriptions() -> None:
    a = _schema()
    b = a.model_copy(deep=True)
    b.tables[0].columns[1].sample_values = ["France"]
    b.tables[0].description = "people"
    b.tables[0].row_count = 99
    assert a.structure_hash() == b.structure_hash()


def test_structure_hash_detects_structural_change() -> None:
    a = _schema()
    b = a.model_copy(deep=True)
    b.tables[0].columns.append(ColumnInfo(name="email", type="TEXT"))
    assert a.structure_hash() != b.structure_hash()
    c = a.model_copy(deep=True)
    c.tables[1].foreign_keys = []
    assert a.structure_hash() != c.structure_hash()


def test_lookup_is_case_insensitive() -> None:
    schema = _schema()
    table = schema.table("CUSTOMERS")
    assert table is not None
    assert table.column("Country") is not None
    assert schema.table("missing") is None


def test_models_forbid_unknown_fields() -> None:
    with pytest.raises(ValueError, match="extra"):
        ColumnInfo(name="x", type="INT", bogus=1)  # type: ignore[call-arg]


def test_correction_attempts() -> None:
    result = QueryResult(question="q", standalone_question="q", success=True)
    assert result.correction_attempts == 0
    result.attempts = [Attempt(number=i, sql="", ok=False, stage="validate") for i in (1, 2, 3)]
    assert result.correction_attempts == 2


def test_key_value_logging(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG")
    get_logger("sqlsage.test").info("thing.happened", rows=3, note="two words")
    err = capsys.readouterr().err
    assert "thing.happened" in err
    assert "rows=3" in err
    assert 'note="two words"' in err


def test_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_output=True)
    get_logger("sqlsage.test").warning("thing.failed", code=7)
    line = capsys.readouterr().err.strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "thing.failed"
    assert payload["code"] == 7
    assert payload["level"] == "warning"
    configure_logging("INFO")  # restore human format for other tests
    logging.getLogger("sqlsage").setLevel(logging.WARNING)

"""The docker seed script (examples/sqlite_to_postgres.py), exercised with a SQLite target."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from sqlsage.execution import SafeExecutor
from sqlsage.schema.introspect import introspect

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "sqlite_to_postgres.py"


@pytest.fixture(scope="module")
def seed() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sqlite_to_postgres", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("InvoiceLine", "invoice_line"),
        ("CustomerId", "customer_id"),
        ("HTTPServer", "http_server"),
        ("already_snake", "already_snake"),
        ("Track Name", "track_name"),
    ],
)
def test_snake(seed: ModuleType, name: str, expected: str) -> None:
    assert seed.snake(name) == expected


def test_normalise_url(seed: ModuleType) -> None:
    assert seed.normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert seed.normalise_url("postgresql://u@h/db") == "postgresql+psycopg://u@h/db"
    assert seed.normalise_url("sqlite:///x.db") == "sqlite:///x.db"


def test_copy_with_snake_case(seed: ModuleType, chinook_db: Path, tmp_path: Path) -> None:
    target = tmp_path / "copy.db"
    rows = seed.main([str(chinook_db), f"sqlite:///{target}", "--snake-case"])
    assert rows == 0  # exit status
    with (
        SafeExecutor(f"sqlite:///{target}") as copy,
        SafeExecutor(f"sqlite:///{chinook_db}") as original,
    ):
        schema = introspect(copy)
        assert "invoice_line" in [t.name for t in schema.tables]
        employee = schema.table("employee")
        assert employee is not None
        assert employee.foreign_keys[0].columns == ["reports_to"]
        for table, renamed in [("Track", "track"), ("InvoiceLine", "invoice_line")]:
            assert (
                copy.execute(f"SELECT COUNT(*) FROM {renamed}").rows
                == original.execute(f"SELECT COUNT(*) FROM {table}").rows
            )
    # Idempotent with --if-empty.
    assert (
        seed.copy_database(
            f"sqlite:///{chinook_db}", f"sqlite:///{target}", snake_case=True, if_empty=True
        )
        == 0
    )

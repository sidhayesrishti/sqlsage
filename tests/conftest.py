from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig

STORE_DDL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    first_name  TEXT NOT NULL,
    email       TEXT,
    country     TEXT
);
CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT,
    unit_price  NUMERIC(10, 2)
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date  TEXT,
    status      TEXT
);
CREATE TABLE order_items (
    order_id    INTEGER NOT NULL REFERENCES orders(order_id),
    product_id  INTEGER NOT NULL REFERENCES products(product_id),
    quantity    INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
"""

STORE_DATA = """
INSERT INTO customers VALUES
  (1, 'Ana',   'ana@example.com',   'Germany'),
  (2, 'Bruno', 'bruno@example.com', 'Brazil'),
  (3, 'Chen',  'chen@example.com',  'China'),
  (4, 'Dana',  NULL,                'Germany');
INSERT INTO products VALUES
  (1, 'Laptop',   'Electronics', 1200.00),
  (2, 'Mouse',    'Electronics',   25.50),
  (3, 'Notebook', 'Stationery',     3.25);
INSERT INTO orders VALUES
  (1, 1, '2023-01-15', 'shipped'),
  (2, 1, '2023-06-02', 'shipped'),
  (3, 2, '2024-02-10', 'pending'),
  (4, 3, '2024-03-01', 'cancelled');
INSERT INTO order_items VALUES
  (1, 1, 1), (1, 2, 2), (2, 3, 10), (3, 2, 1), (4, 1, 1);
"""


def make_store_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(STORE_DDL + STORE_DATA)
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.fixture
def store_db(tmp_path: Path) -> Path:
    return make_store_db(tmp_path / "store.db")


@pytest.fixture
def store_url(store_db: Path) -> str:
    return f"sqlite:///{store_db.as_posix()}"


@pytest.fixture
def config(tmp_path: Path) -> SQLSageConfig:
    cfg = SQLSageConfig()
    cfg.index.dir = str(tmp_path / "index")
    return cfg


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip any SQLSAGE_* variables from the developer's shell."""
    import os

    for name in list(os.environ):
        if name.upper().startswith("SQLSAGE_"):
            monkeypatch.delenv(name, raising=False)


# -- Phase 2 fixtures ------------------------------------------------------------


def _load_setup_chinook():  # type: ignore[no-untyped-def]
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "examples" / "setup_chinook.py"
    spec = importlib.util.spec_from_file_location("setup_chinook", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def chinook_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic (offline, deterministic) Chinook-shaped database."""
    path = tmp_path_factory.mktemp("chinook") / "chinook.db"
    _load_setup_chinook().create_synthetic_chinook(path)
    return path


@pytest.fixture
def chinook_url(chinook_db: Path) -> str:
    return f"sqlite:///{chinook_db.as_posix()}"


@pytest.fixture
def index_config(tmp_path: Path) -> SQLSageConfig:
    """Config that indexes without any model downloads."""
    cfg = SQLSageConfig()
    cfg.index.dir = str(tmp_path / "index")
    cfg.embedding.provider = "hashing"
    cfg.index.vector_backend = "numpy"
    return cfg

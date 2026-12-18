from __future__ import annotations

from typing import Any

import pytest

from sqlsage.core import registry as registry_module
from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import RegistryError
from sqlsage.core.interfaces import Retriever
from sqlsage.core.registry import Registry
from sqlsage.core.types import ScoredDocument
from sqlsage.execution.safe_executor import SafeExecutor


class DummyRetriever(Retriever):
    def __init__(self, k_default: int = 1) -> None:
        self.k_default = k_default

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> DummyRetriever:
        return cls(k_default=deps.get("k_default", config.retrieval.top_k))

    def retrieve(self, question: str, k: int) -> list[ScoredDocument]:
        return []


def test_register_and_create() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)
    reg.add("retriever", "dummy", DummyRetriever)
    obj = reg.create("retriever", "dummy", SQLSageConfig(), k_default=7)
    assert isinstance(obj, DummyRetriever)
    assert obj.k_default == 7
    assert reg.names("retriever") == ["dummy"]


def test_decorator_registration() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)

    @reg.register("retriever", "decorated")
    class Decorated(DummyRetriever):
        pass

    assert reg.get("retriever", "decorated") is Decorated


def test_builtin_executor_is_lazy_and_resolves(store_url: str) -> None:
    reg = Registry(load_entry_points=False)
    assert reg._entries["executor"]["safe"] == "sqlsage.execution.safe_executor:SafeExecutor"
    assert reg.get("executor", "safe") is SafeExecutor
    ex = reg.create("executor", "safe", SQLSageConfig(), db_url=store_url)
    try:
        assert isinstance(ex, SafeExecutor)
    finally:
        ex.close()  # type: ignore[attr-defined]


def test_unknown_component_lists_available() -> None:
    reg = Registry(load_entry_points=False)
    with pytest.raises(RegistryError, match=r"available: safe"):
        reg.get("executor", "turbo")


def test_unknown_category() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)
    with pytest.raises(RegistryError, match="Unknown component category"):
        reg.add("frobnicator", "x", DummyRetriever)


def test_duplicate_requires_replace() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)
    reg.add("retriever", "dummy", DummyRetriever)
    with pytest.raises(RegistryError, match="already registered"):
        reg.add("retriever", "dummy", DummyRetriever)
    reg.add("retriever", "dummy", DummyRetriever, replace=True)


def test_wrong_interface_rejected() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)
    with pytest.raises(RegistryError, match="must subclass Retriever"):
        reg.add("retriever", "bad", SafeExecutor)
    reg.add("retriever", "lazy_bad", "sqlsage.execution.safe_executor:SafeExecutor")
    with pytest.raises(RegistryError, match="must subclass Retriever"):
        reg.get("retriever", "lazy_bad")


def test_bad_lazy_paths() -> None:
    reg = Registry(load_builtins=False, load_entry_points=False)
    reg.add("retriever", "no_colon", "sqlsage.execution.safe_executor")
    reg.add("retriever", "no_module", "sqlsage.does_not_exist:Thing")
    reg.add("retriever", "no_attr", "sqlsage.execution.safe_executor:Nope")
    with pytest.raises(RegistryError, match="module:Class"):
        reg.get("retriever", "no_colon")
    with pytest.raises(RegistryError, match="optional dependency"):
        reg.get("retriever", "no_module")
    with pytest.raises(RegistryError, match="no attribute"):
        reg.get("retriever", "no_attr")


class _FakeEntryPoint:
    def __init__(self, name: str, hook: Any) -> None:
        self.name = name
        self._hook = hook

    def load(self) -> Any:
        return self._hook


def test_entry_point_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    def good_plugin(reg: Registry) -> None:
        reg.add("retriever", "from_plugin", DummyRetriever)

    def broken_plugin(reg: Registry) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda group: [
            _FakeEntryPoint("broken", broken_plugin),
            _FakeEntryPoint("good", good_plugin),
        ],
    )
    reg = Registry(load_builtins=False)
    # A broken plugin is logged and skipped, not fatal.
    assert reg.names("retriever") == ["from_plugin"]

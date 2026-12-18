"""Component registry — the plugin half of the microkernel.

Components are registered under ``(category, name)``. A registration can be a
class or a lazy ``"package.module:ClassName"`` string; lazy entries are imported
only when first used, so selecting the BM25 retriever never imports torch.

Three ways to register:

* built-ins, listed in :data:`BUILTINS` below;
* the ``@register("retriever", "my_retriever")`` decorator;
* third-party packages exposing an entry point in the ``sqlsage.plugins`` group
  that resolves to ``def plugin(registry: Registry) -> None``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, TypeVar

from sqlsage.core.errors import RegistryError
from sqlsage.core.interfaces import INTERFACES, Component
from sqlsage.core.logging import get_logger

log = get_logger(__name__)

ENTRY_POINT_GROUP = "sqlsage.plugins"

#: Built-in components, resolved lazily. Grows as phases add implementations.
BUILTINS: dict[str, dict[str, str]] = {
    "executor": {"safe": "sqlsage.execution.safe_executor:SafeExecutor"},
    "indexer": {"default": "sqlsage.index.indexer:DefaultIndexer"},
    "retriever": {
        "hybrid": "sqlsage.linking.retrievers:HybridRetriever",
        "dense": "sqlsage.linking.retrievers:DenseRetriever",
        "bm25": "sqlsage.linking.retrievers:BM25Retriever",
    },
    "linker": {"default": "sqlsage.linking.linker:DefaultLinker"},
    "generator": {"llm": "sqlsage.generation.generator:LLMGenerator"},
    "validator": {"default": "sqlsage.validation.validator:DefaultValidator"},
    "embedder": {
        "sentence_transformers": "sqlsage.index.embeddings:SentenceTransformerEmbedder",
        "hashing": "sqlsage.index.embeddings:HashingEmbedder",
    },
    "llm": {
        "ollama": "sqlsage.generation.llm:OllamaClient",
        "openai_compatible": "sqlsage.generation.llm:OpenAICompatibleClient",
    },
}

C = TypeVar("C", bound=type[Component])


class Registry:
    def __init__(self, *, load_builtins: bool = True, load_entry_points: bool = True) -> None:
        self._entries: dict[str, dict[str, type[Component] | str]] = {cat: {} for cat in INTERFACES}
        self._entry_points_loaded = not load_entry_points
        if load_builtins:
            for category, entries in BUILTINS.items():
                for name, target in entries.items():
                    self.add(category, name, target)

    # -- registration -----------------------------------------------------

    def add(
        self,
        category: str,
        name: str,
        target: type[Component] | str,
        *,
        replace: bool = False,
    ) -> None:
        if category not in self._entries:
            raise RegistryError(
                f"Unknown component category {category!r}; expected one of {sorted(self._entries)}"
            )
        if name in self._entries[category] and not replace:
            raise RegistryError(
                f"{category!r} component {name!r} is already registered "
                "(pass replace=True to override)"
            )
        if not isinstance(target, str):
            self._check_class(category, name, target)
        self._entries[category][name] = target

    def register(self, category: str, name: str, *, replace: bool = False) -> Callable[[C], C]:
        """Class decorator form of :meth:`add`."""

        def decorator(cls: C) -> C:
            self.add(category, name, cls, replace=replace)
            return cls

        return decorator

    # -- lookup -----------------------------------------------------------

    def names(self, category: str) -> list[str]:
        self._ensure_entry_points()
        return sorted(self._entries.get(category, {}))

    def get(self, category: str, name: str) -> type[Component]:
        self._ensure_entry_points()
        try:
            target = self._entries[category][name]
        except KeyError:
            available = ", ".join(sorted(self._entries.get(category, {}))) or "none"
            raise RegistryError(
                f"No {category!r} component named {name!r} (available: {available})"
            ) from None
        if isinstance(target, str):
            target = self._import(target)
            self._check_class(category, name, target)
            self._entries[category][name] = target
        return target

    def create(self, category: str, name: str, config: Any, **deps: Any) -> Component:
        """Instantiate a component via its ``from_config`` factory."""
        cls = self.get(category, name)
        log.debug("component.create", category=category, name=name, cls=cls.__qualname__)
        return cls.from_config(config, **deps)

    # -- internals --------------------------------------------------------

    @staticmethod
    def _check_class(category: str, name: str, target: object) -> None:
        iface = INTERFACES[category]
        if not (isinstance(target, type) and issubclass(target, iface)):
            raise RegistryError(
                f"{category!r} component {name!r} must subclass {iface.__name__}, got {target!r}"
            )

    @staticmethod
    def _import(path: str) -> type[Component]:
        module_name, sep, attr = path.partition(":")
        if not sep:
            raise RegistryError(f"Lazy component path {path!r} must look like 'module:Class'")
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise RegistryError(
                f"Could not import {module_name!r} for component {path!r}: {exc}. "
                "Is the matching optional dependency installed (e.g. pip install 'sqlsage[ml]')?"
            ) from exc
        try:
            return getattr(module, attr)
        except AttributeError:
            raise RegistryError(f"Module {module_name!r} has no attribute {attr!r}") from None

    def _ensure_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            try:
                hook = ep.load()
                hook(self)
            except Exception as exc:  # noqa: BLE001 - a broken plugin must not kill the app
                log.warning("plugin.load_failed", entry_point=ep.name, error=str(exc))
            else:
                log.info("plugin.loaded", entry_point=ep.name)


_default: Registry | None = None


def default_registry() -> Registry:
    """Process-wide registry used by the pipeline unless one is injected."""
    global _default
    if _default is None:
        _default = Registry()
    return _default


def register(category: str, name: str, *, replace: bool = False) -> Callable[[C], C]:
    """Decorator registering a component in the default registry."""
    return default_registry().register(category, name, replace=replace)

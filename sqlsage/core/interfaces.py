"""Abstract plugin contracts.

The pipeline (the microkernel) only ever talks to these abstract classes.
Concrete implementations register themselves in :mod:`sqlsage.core.registry`
under a category and a name, and ``config.yaml`` picks which one is used — so
swapping, say, the retriever never requires touching the pipeline.

Every component is constructed through :meth:`Component.from_config`, which
receives the full config plus named runtime dependencies (``db_url``, an
``llm`` instance, an ``executor`` ...). Implementations take what they need and
ignore the rest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from sqlsage.core.types import (
    ChatMessage,
    ExecutionResult,
    GeneratedSQL,
    GenerationRequest,
    IndexStatus,
    LLMResponse,
    SchemaDocument,
    SchemaInfo,
    SchemaSubset,
    ScoredDocument,
    ValidationResult,
)

if TYPE_CHECKING:
    from sqlsage.core.config import SQLSageConfig


class Component(ABC):  # noqa: B024 - intentionally abstract-method-free base
    """Base class of every pluggable component."""

    #: Registry category; set by each interface below.
    category: ClassVar[str] = ""

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> Component:
        """Build an instance from configuration and runtime dependencies.

        The default implementation calls the no-argument constructor; most
        implementations override this to pull their own config section.
        """
        return cls()


class LLMClient(Component):
    """A chat-completion model."""

    category = "llm"

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse: ...


class Embedder(Component):
    """Text -> dense vector encoder."""

    category = "embedder"

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed documents. Vectors should be L2-normalised."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (models with asymmetric prompts override this)."""
        return self.embed([text])[0]

    @property
    @abstractmethod
    def model_name(self) -> str: ...


class SearchIndex(ABC):
    """A persisted search structure over schema documents (vector or lexical)."""

    @abstractmethod
    def build(self, docs: Sequence[SchemaDocument]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int) -> list[ScoredDocument]: ...


class SchemaIndexer(Component):
    """Offline step: introspect a database and build every index for it."""

    category = "indexer"

    @abstractmethod
    def index(self, *, force: bool = False) -> IndexStatus:
        """Build (or rebuild, if the schema hash changed or ``force``) all indexes."""

    @abstractmethod
    def status(self) -> IndexStatus: ...


class Retriever(Component):
    """Rank schema documents by relevance to a question."""

    category = "retriever"

    @abstractmethod
    def retrieve(self, question: str, k: int) -> list[ScoredDocument]: ...


class SchemaLinker(Component):
    """Turn a question into the compact schema subset the generator sees."""

    category = "linker"

    @abstractmethod
    def link(self, question: str) -> SchemaSubset: ...

    @abstractmethod
    def widen(self, subset: SchemaSubset, missing: Sequence[str]) -> SchemaSubset:
        """Return a larger subset that also covers ``missing`` identifiers."""

    @abstractmethod
    def full_schema(self) -> SchemaSubset:
        """The entire schema as a subset (used by ablations and as a fallback)."""


class SQLGenerator(Component):
    """Produce SQL for a question given a schema subset and context."""

    category = "generator"

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GeneratedSQL: ...


class SQLValidator(Component):
    """Static + dry-run checks of a candidate query."""

    category = "validator"

    @abstractmethod
    def validate(self, sql: str, schema: SchemaInfo) -> ValidationResult: ...


class QueryExecutor(Component):
    """Runs read-only queries against a database."""

    category = "executor"

    @property
    @abstractmethod
    def dialect(self) -> str:
        """sqlglot dialect name of the target database (``sqlite``, ``postgres``)."""

    @abstractmethod
    def execute(self, sql: str, *, row_limit: int | None = None) -> ExecutionResult: ...

    @abstractmethod
    def explain(self, sql: str) -> None:
        """Dry-run ``sql`` (``EXPLAIN``); raise on failure, return ``None`` on success."""

    @abstractmethod
    def close(self) -> None: ...


#: All interface classes, keyed by registry category.
INTERFACES: dict[str, type[Component]] = {
    cls.category: cls
    for cls in (
        LLMClient,
        Embedder,
        SchemaIndexer,
        Retriever,
        SchemaLinker,
        SQLGenerator,
        SQLValidator,
        QueryExecutor,
    )
}

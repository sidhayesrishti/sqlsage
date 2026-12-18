"""Built-in retrievers over a loaded schema index.

* ``bm25``   — lexical, identifier-aware; strong on exact names and values.
* ``dense``  — embeddings; strong on paraphrase ("sales" -> ``Invoice.Total``).
* ``hybrid`` — both, fused with Reciprocal Rank Fusion (the default).

All three take the :class:`~sqlsage.index.indexer.LoadedIndex` as the
``index`` dependency, so they never touch the database.
"""

from __future__ import annotations

from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import SQLSageError
from sqlsage.core.interfaces import Retriever
from sqlsage.core.types import ScoredDocument
from sqlsage.index.indexer import LoadedIndex
from sqlsage.index.vector_store import VectorStore
from sqlsage.linking.fusion import reciprocal_rank_fusion


def _require_index(cls: type, deps: dict[str, Any]) -> LoadedIndex:
    index = deps.get("index")
    if not isinstance(index, LoadedIndex):
        raise SQLSageError(f"{cls.__name__} needs a loaded schema index (dependency 'index')")
    return index


def _require_vectors(index: LoadedIndex, strategy: str) -> VectorStore:
    if index.vectors is None:
        raise SQLSageError(
            f"The {strategy!r} retrieval strategy needs the vector index, "
            "but the index was loaded without it"
        )
    return index.vectors


class BM25Retriever(Retriever):
    def __init__(self, index: LoadedIndex) -> None:
        self.index = index

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> BM25Retriever:
        return cls(_require_index(cls, deps))

    def retrieve(self, question: str, k: int) -> list[ScoredDocument]:
        return self.index.bm25.search(question, k)


class DenseRetriever(Retriever):
    def __init__(self, index: LoadedIndex) -> None:
        self.vectors = _require_vectors(index, "dense")

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> DenseRetriever:
        return cls(_require_index(cls, deps))

    def retrieve(self, question: str, k: int) -> list[ScoredDocument]:
        if not question.strip():
            return []
        return self.vectors.search(question, k)


class HybridRetriever(Retriever):
    """Dense + BM25, each asked for ``k`` candidates, fused with RRF."""

    def __init__(self, index: LoadedIndex, *, rrf_k: int = 60) -> None:
        self.dense = DenseRetriever(index)
        self.bm25 = BM25Retriever(index)
        self.rrf_k = rrf_k

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> HybridRetriever:
        return cls(_require_index(cls, deps), rrf_k=config.retrieval.rrf_k)

    def retrieve(self, question: str, k: int) -> list[ScoredDocument]:
        return reciprocal_rank_fusion(
            [self.dense.retrieve(question, k), self.bm25.retrieve(question, k)],
            k=self.rrf_k,
            limit=k,
        )


#: Built-in strategies that never need the vector index. Anything else (including
#: plugin retrievers) gets it loaded, which is the safe default.
LEXICAL_STRATEGIES = frozenset({"bm25"})

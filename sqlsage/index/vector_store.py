"""Dense index over schema documents.

Two interchangeable backends behind one interface:

* :class:`ChromaVectorStore` — persistent ChromaDB collection (cosine HNSW).
  We pass embeddings explicitly and disable Chroma's own embedding function
  and telemetry, so nothing is downloaded or sent anywhere.
* :class:`NumpyVectorStore` — a normalised matrix and a dot product. Exact
  search, zero extra dependencies; ideal for tests and small schemas, where
  "small" covers practically every real database (a 300-table warehouse is
  still only a few thousand documents).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sqlsage.core.errors import IndexNotFoundError, SQLSageError
from sqlsage.core.interfaces import Embedder, SearchIndex
from sqlsage.core.types import SchemaDocument, ScoredDocument


class VectorStore(SearchIndex):
    backend: str = ""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def save(self, directory: Path) -> None:
        """Persist to ``directory`` (Chroma persists as it builds)."""


class NumpyVectorStore(VectorStore):
    backend = "numpy"
    MATRIX_FILE = "vectors.npy"
    DOCS_FILE = "vector_docs.json"

    def __init__(self, embedder: Embedder) -> None:
        super().__init__(embedder)
        self._docs: list[SchemaDocument] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._docs)

    def build(self, docs: Sequence[SchemaDocument]) -> None:
        self._docs = list(docs)
        vectors = self.embedder.embed([d.text for d in self._docs])
        self._matrix = np.asarray(vectors, dtype=np.float32).reshape(len(self._docs), -1)

    def search(self, query: str, k: int) -> list[ScoredDocument]:
        if not self._docs:
            return []
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        scores = self._matrix @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            ScoredDocument(doc=self._docs[i], score=float(scores[i]), source="dense") for i in order
        ]

    def save(self, directory: Path) -> None:
        np.save(directory / self.MATRIX_FILE, self._matrix)
        (directory / self.DOCS_FILE).write_text(
            json.dumps([d.model_dump(mode="json") for d in self._docs]), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> NumpyVectorStore:
        matrix_path = directory / cls.MATRIX_FILE
        if not matrix_path.is_file():
            raise IndexNotFoundError(f"No numpy vector index in {directory}")
        store = cls(embedder)
        store._matrix = np.load(matrix_path)
        store._docs = [
            SchemaDocument.model_validate(d)
            for d in json.loads((directory / cls.DOCS_FILE).read_text(encoding="utf-8"))
        ]
        return store


class ChromaVectorStore(VectorStore):
    backend = "chroma"
    DIR_NAME = "chroma"
    COLLECTION = "schema_documents"

    def __init__(self, embedder: Embedder, directory: Path) -> None:
        super().__init__(embedder)
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            raise SQLSageError(
                "chromadb is not installed. Run: pip install 'sqlsage[ml]' "
                "(or set index.vector_backend: numpy)"
            ) from exc
        self.path = directory / self.DIR_NAME
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection: Any = None

    def _new_collection(self) -> Any:
        # Chroma raises different exception types for "does not exist" across versions.
        with contextlib.suppress(Exception):
            self._client.delete_collection(self.COLLECTION)
        return self._client.create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def build(self, docs: Sequence[SchemaDocument]) -> None:
        self._collection = self._new_collection()
        if not docs:
            return
        embeddings = self.embedder.embed([d.text for d in docs])
        batch = 2000  # stay under Chroma's max batch size
        for start in range(0, len(docs), batch):
            chunk = docs[start : start + batch]
            self._collection.add(
                ids=[d.id for d in chunk],
                embeddings=embeddings[start : start + batch],
                documents=[d.text for d in chunk],
                metadatas=[{"doc": d.model_dump_json()} for d in chunk],
            )

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> ChromaVectorStore:
        if not (directory / cls.DIR_NAME).is_dir():
            raise IndexNotFoundError(f"No Chroma index in {directory}")
        store = cls(embedder, directory)
        try:
            store._collection = store._client.get_collection(
                cls.COLLECTION, embedding_function=None
            )
        except Exception as exc:
            raise IndexNotFoundError(f"Chroma collection missing in {directory}: {exc}") from exc
        return store

    def __len__(self) -> int:
        return int(self._collection.count()) if self._collection is not None else 0

    def search(self, query: str, k: int) -> list[ScoredDocument]:
        count = len(self)
        if count == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, count),
            include=["metadatas", "distances"],
        )
        out = []
        for meta, distance in zip(result["metadatas"][0], result["distances"][0], strict=True):
            doc = SchemaDocument.model_validate_json(meta["doc"])
            out.append(ScoredDocument(doc=doc, score=1.0 - float(distance), source="dense"))
        return out

    def close(self) -> None:
        # Release file handles (matters on Windows before deleting the directory).
        self._collection = None
        clear = getattr(self._client, "_system", None)
        if clear is not None and hasattr(clear, "stop"):
            clear.stop()


def create_vector_store(backend: str, embedder: Embedder, directory: Path) -> VectorStore:
    if backend == "numpy":
        return NumpyVectorStore(embedder)
    if backend == "chroma":
        return ChromaVectorStore(embedder, directory)
    raise SQLSageError(f"Unknown vector backend {backend!r} (expected 'chroma' or 'numpy')")


def load_vector_store(backend: str, embedder: Embedder, directory: Path) -> VectorStore:
    if backend == "numpy":
        return NumpyVectorStore.load(directory, embedder)
    if backend == "chroma":
        return ChromaVectorStore.load(directory, embedder)
    raise SQLSageError(f"Unknown vector backend {backend!r} (expected 'chroma' or 'numpy')")

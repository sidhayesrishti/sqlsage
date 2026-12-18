"""The default :class:`SchemaIndexer`: introspect, sample, describe, build indexes.

On-disk layout, one directory per database under ``index.dir``::

    .sqlsage/<db-key>/
        manifest.json      written LAST; its presence means "complete index"
        schema.json        SchemaInfo with samples and descriptions
        bm25.json          BM25 documents + tokens
        fk_graph.json      join graph
        chroma/ | vectors.npy + vector_docs.json
        descriptions.json  LLM description cache (survives rebuilds)

Re-indexing is skipped when the manifest's *fingerprint* matches: a hash of
the schema structure plus every setting that changes index contents
(embedding model, sampling limits, PII patterns, vector backend ...). So a
schema change *or* switching the embedding model triggers a rebuild, and
nothing else does. ``force=True`` always rebuilds (e.g. to refresh samples
after large data changes).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import IndexNotFoundError
from sqlsage.core.interfaces import Embedder, LLMClient, SchemaIndexer
from sqlsage.core.logging import get_logger
from sqlsage.core.types import IndexStatus, SchemaDocument, SchemaInfo
from sqlsage.execution.backends import parse_db_url
from sqlsage.execution.safe_executor import SafeExecutor
from sqlsage.index.bm25_store import BM25Store
from sqlsage.index.documents import bm25_tokens, build_documents
from sqlsage.index.fk_graph import FKGraph
from sqlsage.index.vector_store import VectorStore, create_vector_store, load_vector_store
from sqlsage.schema.describer import SchemaDescriber
from sqlsage.schema.introspect import introspect
from sqlsage.schema.sampler import ValueSampler

log = get_logger(__name__)

#: Bump when the on-disk format changes; old indexes then read as stale.
INDEX_FORMAT_VERSION = 1

MANIFEST = "manifest.json"
SCHEMA_FILE = "schema.json"
DESCRIPTIONS_FILE = "descriptions.json"


def mask_url(db_url: str) -> str:
    """The URL with any password hidden (SQLite URLs, which have none, are kept verbatim:
    SQLAlchemy would percent-encode a Windows drive colon)."""
    url = parse_db_url(db_url)
    if url.get_backend_name() == "sqlite":
        return db_url
    return url.render_as_string(hide_password=True)


def db_key(db_url: str) -> str:
    """Stable, filesystem-safe directory name for a database."""
    url = parse_db_url(db_url)
    if url.get_backend_name() == "sqlite" and url.database:
        ident = str(Path(url.database).expanduser().resolve()).lower()
        label = Path(url.database).stem
    else:
        # Built by hand: URL.set(password=None) means "unchanged" in SQLAlchemy,
        # and the key must not depend on the password or the driver.
        ident = (
            f"{url.get_backend_name()}://{url.username or ''}@{url.host or ''}:"
            f"{url.port or ''}/{url.database or ''}"
        )
        label = f"{url.host or 'local'}-{url.database or 'db'}"
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:40]
    return f"{label}-{hashlib.sha1(ident.encode('utf-8')).hexdigest()[:10]}"


def index_dir_for(config: SQLSageConfig, db_url: str) -> Path:
    return Path(config.index.dir).expanduser() / db_key(db_url)


@dataclass
class LoadedIndex:
    """Everything schema linking needs, loaded from disk."""

    schema: SchemaInfo
    documents: list[SchemaDocument]
    bm25: BM25Store
    vectors: VectorStore | None
    graph: FKGraph
    manifest: dict[str, Any]


class DefaultIndexer(SchemaIndexer):
    def __init__(
        self,
        db_url: str,
        config: SQLSageConfig,
        *,
        executor: SafeExecutor | None = None,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.db_url = db_url
        self.config = config
        self._executor = executor
        self._owns_executor = executor is None
        self._embedder = embedder
        self._injected_embedder_name = embedder.model_name if embedder is not None else None
        self.llm = llm
        self.directory = index_dir_for(config, db_url)

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> DefaultIndexer:
        db_url = deps.get("db_url") or config.database.url
        if not db_url:
            raise IndexNotFoundError("No database URL given (pass one or set database.url)")
        return cls(
            db_url,
            config,
            executor=deps.get("executor"),
            embedder=deps.get("embedder"),
            llm=deps.get("llm"),
        )

    # -- lazily built dependencies ------------------------------------------

    @property
    def executor(self) -> SafeExecutor:
        if self._executor is None:
            self._executor = SafeExecutor.from_config(self.config, db_url=self.db_url)
        return self._executor

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            from sqlsage.core.registry import default_registry

            self._embedder = default_registry().create(  # type: ignore[assignment]
                "embedder", self.config.embedding.provider, self.config
            )
        assert self._embedder is not None
        return self._embedder

    def close(self) -> None:
        if self._owns_executor and self._executor is not None:
            self._executor.close()
            self._executor = None

    def __enter__(self) -> DefaultIndexer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- fingerprint / manifest ---------------------------------------------

    def _embedding_model(self) -> str:
        # Derived from config (not the instance) so the fingerprint does not
        # depend on whether the model happens to be loaded yet.
        if self._injected_embedder_name is not None:
            return self._injected_embedder_name
        emb = self.config.embedding
        return emb.provider if emb.provider == "hashing" else f"{emb.provider}:{emb.model}"

    def _settings(self) -> dict[str, Any]:
        idx = self.config.index
        settings: dict[str, Any] = {
            "format": INDEX_FORMAT_VERSION,
            "embedding_model": self._embedding_model(),
            "vector_backend": idx.vector_backend,
            "samples_per_column": idx.samples_per_column,
            "max_sample_cardinality": idx.max_sample_cardinality,
            "max_value_length": idx.max_value_length,
            "pii_patterns": list(idx.pii_patterns),
            "include_views": idx.include_views,
            "infer_foreign_keys": idx.infer_foreign_keys,
            "db_schema": self.config.database.db_schema,
            "describe_with_llm": idx.describe_with_llm,
        }
        if idx.describe_with_llm:
            settings["describe_model"] = self.llm.model_name if self.llm else self.config.llm.model
        return settings

    @staticmethod
    def _fingerprint(schema_hash: str, settings: dict[str, Any]) -> str:
        blob = json.dumps({"schema": schema_hash, "settings": settings}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _read_manifest(self) -> dict[str, Any] | None:
        path = self.directory / MANIFEST
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("index.manifest_unreadable", path=str(path), error=str(exc))
            return None
        return data if isinstance(data, dict) else None

    def _introspect(self) -> SchemaInfo:
        return introspect(
            self.executor,
            db_schema=self.config.database.db_schema,
            include_views=self.config.index.include_views,
        )

    def _status(
        self,
        manifest: dict[str, Any] | None,
        current_hash: str | None,
        *,
        reused: bool = False,
        elapsed_ms: float = 0.0,
    ) -> IndexStatus:
        base = {"db_url": mask_url(self.db_url), "index_dir": str(self.directory)}
        if manifest is None:
            return IndexStatus(
                **base,
                indexed=False,
                current_hash=current_hash,
                stale=True,
                stale_reason="not indexed",
            )
        stale_reason = None
        if current_hash is not None and manifest.get("schema_hash") != current_hash:
            stale_reason = "schema changed"
        elif manifest.get("settings") != self._settings():
            stale_reason = "index settings changed"
        return IndexStatus(
            **base,
            indexed=True,
            schema_hash=manifest.get("schema_hash"),
            current_hash=current_hash,
            stale=stale_reason is not None,
            stale_reason=stale_reason,
            reused=reused,
            tables=manifest.get("tables", 0),
            columns=manifest.get("columns", 0),
            documents=manifest.get("documents", 0),
            sampled_columns=manifest.get("sampled_columns", 0),
            embedding_model=manifest.get("settings", {}).get("embedding_model"),
            indexed_at=manifest.get("indexed_at"),
            elapsed_ms=elapsed_ms,
        )

    # -- SchemaIndexer API --------------------------------------------------

    def status(self) -> IndexStatus:
        return self._status(self._read_manifest(), self._introspect().structure_hash())

    def index(self, *, force: bool = False) -> IndexStatus:
        started = time.perf_counter()
        schema = self._introspect()
        schema_hash = schema.structure_hash()
        settings = self._settings()
        fingerprint = self._fingerprint(schema_hash, settings)

        manifest = self._read_manifest()
        if not force and manifest and manifest.get("fingerprint") == fingerprint:
            log.info("index.up_to_date", db=mask_url(self.db_url), dir=str(self.directory))
            return self._status(
                manifest,
                schema_hash,
                reused=True,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        reason = "forced" if force else ("new" if manifest is None else "stale")
        log.info("index.build", db=mask_url(self.db_url), reason=reason)
        self._clear_index_files()
        self.directory.mkdir(parents=True, exist_ok=True)

        timings: dict[str, float] = {}

        def lap(name: str, t0: float) -> float:
            now = time.perf_counter()
            timings[name] = round((now - t0) * 1000, 1)
            return now

        t = time.perf_counter()
        sampler = ValueSampler.from_index_config(
            self.executor, self.config.index, db_schema=self.config.database.db_schema
        )
        schema = sampler.sample(schema)
        t = lap("sample_ms", t)

        if self.config.index.describe_with_llm:
            if self.llm is None:
                log.warning("index.describe_skipped", reason="no LLM client supplied")
            else:
                schema = SchemaDescriber(self.llm, self.directory / DESCRIPTIONS_FILE).describe(
                    schema
                )
            t = lap("describe_ms", t)

        docs = build_documents(schema)
        bm25 = BM25Store(doc_tokenizer=lambda d: bm25_tokens(d, schema))
        bm25.build(docs)
        bm25.save(self.directory)
        t = lap("bm25_ms", t)

        vectors = create_vector_store(
            self.config.index.vector_backend, self.embedder, self.directory
        )
        vectors.build(docs)
        vectors.save(self.directory)
        t = lap("vector_ms", t)

        graph = FKGraph.from_schema(schema, infer=self.config.index.infer_foreign_keys)
        graph.save(self.directory)
        t = lap("graph_ms", t)

        (self.directory / SCHEMA_FILE).write_text(schema.model_dump_json(), encoding="utf-8")

        new_manifest = {
            "format": INDEX_FORMAT_VERSION,
            "db_url": mask_url(self.db_url),
            "dialect": schema.dialect,
            "schema_hash": schema_hash,
            "fingerprint": fingerprint,
            "settings": settings,
            "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tables": len(schema.tables),
            "columns": sum(len(tb.columns) for tb in schema.tables),
            "documents": len(docs),
            "sampled_columns": sum(
                bool(c.known_values) for tb in schema.tables for c in tb.columns
            ),
            "fk_edges": graph.graph.number_of_edges(),
            "inferred_fk_edges": sum(
                all(j["inferred"] for j in d["joins"]) for *_, d in graph.graph.edges(data=True)
            ),
            "timings": timings,
        }
        tmp = self.directory / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        tmp.replace(self.directory / MANIFEST)  # atomic: a crash leaves no manifest

        elapsed = (time.perf_counter() - started) * 1000
        log.info(
            "index.done",
            tables=new_manifest["tables"],
            documents=len(docs),
            fk_edges=new_manifest["fk_edges"],
            elapsed_ms=round(elapsed, 1),
        )
        return self._status(new_manifest, schema_hash, elapsed_ms=elapsed)

    def load(self, *, with_vectors: bool = True) -> LoadedIndex:
        """Load a built index. Raises :class:`IndexNotFoundError` if there is none."""
        manifest = self._read_manifest()
        if manifest is None:
            raise IndexNotFoundError(
                f"Database {mask_url(self.db_url)} is not indexed yet. "
                f"Run: sqlsage index {mask_url(self.db_url)}"
            )
        schema = SchemaInfo.model_validate_json(
            (self.directory / SCHEMA_FILE).read_text(encoding="utf-8")
        )
        vectors = None
        if with_vectors:
            backend = manifest["settings"]["vector_backend"]
            vectors = load_vector_store(backend, self.embedder, self.directory)
        bm25 = BM25Store.load(self.directory)
        return LoadedIndex(
            schema=schema,
            documents=bm25.documents,
            bm25=bm25,
            vectors=vectors,
            graph=FKGraph.load(self.directory),
            manifest=manifest,
        )

    def _clear_index_files(self) -> None:
        """Remove everything except the description cache (which is still valid per-table)."""
        if not self.directory.is_dir():
            return
        for child in self.directory.iterdir():
            if child.name == DESCRIPTIONS_FILE:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

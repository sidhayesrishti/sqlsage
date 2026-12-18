"""HTTP API (FastAPI).

Endpoints:

* ``GET  /health``: liveness and version;
* ``GET  /status?db_url=``: index status (no rebuild);
* ``POST /index``: ``{db_url?, force?}`` -> index status;
* ``POST /query``: ``{question, db_url?, session_id?, max_rows?}`` -> answer plus
  ``session_id``. Reuse the returned id to ask follow-up questions;
* ``DELETE /sessions/{session_id}``: forget a conversation.

``db_url`` defaults to ``database.url`` from config, which is how the Docker
setup points the API at its Postgres. With ``server.allow_request_db_url:
false``, requests may not choose a different database. Set that whenever the
API is reachable by people who should not read arbitrary files on the host
through SQLite URLs.

One :class:`~sqlsage.core.pipeline.Pipeline` is built per database and cached.
Building it loads the embedding model and checks the index; queries then reuse
it. Handlers are sync functions, which FastAPI runs in a thread pool. Pipelines
are safe to share between threads (read-only index, per-query executor state,
an httpx client), and per-database locks stop two requests from building the
same pipeline or index at once.
"""

from __future__ import annotations

import hashlib
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from sqlsage import __version__
from sqlsage.core.config import SQLSageConfig, load_config
from sqlsage.core.errors import (
    ConfigError,
    DatabaseConnectionError,
    IndexNotFoundError,
    LLMError,
    SQLSageError,
    UnsupportedDatabaseError,
)
from sqlsage.core.logging import get_logger
from sqlsage.core.pipeline import Pipeline
from sqlsage.core.types import IndexStatus, QueryResult
from sqlsage.index.indexer import DefaultIndexer, mask_url
from sqlsage.memory import SessionStore

log = get_logger(__name__)

PipelineFactory = Callable[[SQLSageConfig, str], Pipeline]


class IndexRequest(BaseModel):
    db_url: str | None = None
    force: bool = False


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    db_url: str | None = None
    session_id: str | None = Field(default=None, max_length=128)
    #: Rows included in the response (the query itself is capped by execution.row_limit).
    max_rows: int | None = Field(default=None, ge=0)


class QueryResponse(QueryResult):
    session_id: str


class HealthResponse(BaseModel):
    status: str
    version: str


def _status_code(exc: SQLSageError) -> int:
    if isinstance(exc, LLMError):
        return 502
    if isinstance(exc, IndexNotFoundError):
        return 404
    if isinstance(exc, (ConfigError, UnsupportedDatabaseError, DatabaseConnectionError)):
        return 400
    return 400


class PipelineManager:
    """Caches one pipeline per database; serialises builds per database."""

    def __init__(self, config: SQLSageConfig, factory: PipelineFactory) -> None:
        self.config = config
        self.factory = factory
        self._pipelines: dict[str, Pipeline] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def lock(self, db_url: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(db_url, threading.Lock())

    def get(self, db_url: str) -> Pipeline:
        pipeline = self._pipelines.get(db_url)
        if pipeline is not None:
            return pipeline
        with self.lock(db_url):
            pipeline = self._pipelines.get(db_url)
            if pipeline is None:
                log.info("api.pipeline_build", db=mask_url(db_url))
                pipeline = self.factory(self.config, db_url)
                self._pipelines[db_url] = pipeline
            return pipeline

    def invalidate(self, db_url: str) -> None:
        pipeline = self._pipelines.pop(db_url, None)
        if pipeline is not None:
            pipeline.close()

    def close(self) -> None:
        for db_url in list(self._pipelines):
            self.invalidate(db_url)


def create_app(
    config: SQLSageConfig | None = None,
    *,
    pipeline_factory: PipelineFactory | None = None,
) -> FastAPI:
    config = config or load_config()
    factory = pipeline_factory or (lambda cfg, url: Pipeline.from_config(cfg, url))
    manager = PipelineManager(config, factory)
    sessions = SessionStore(
        max_sessions=config.server.max_sessions, max_turns=config.memory.max_turns
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        manager.close()  # release DB connections and HTTP clients on shutdown

    app = FastAPI(
        title="SQLSage",
        version=__version__,
        description="Local Text-to-SQL with hybrid schema linking and self-correction.",
        lifespan=lifespan,
    )
    app.state.manager = manager
    app.state.sessions = sessions

    @app.exception_handler(SQLSageError)
    def sqlsage_error(_: Any, exc: SQLSageError) -> JSONResponse:
        return JSONResponse(
            status_code=_status_code(exc),
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    def resolve_db(db_url: str | None) -> str:
        default = config.database.url
        if db_url and db_url != default and not config.server.allow_request_db_url:
            raise HTTPException(
                403, "This server only answers questions about its configured database."
            )
        resolved = db_url or default
        if not resolved:
            raise HTTPException(400, "No db_url given and database.url is not configured.")
        return resolved

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.get("/status", response_model=IndexStatus)
    def status(db_url: str | None = Query(default=None)) -> IndexStatus:
        url = resolve_db(db_url)
        with DefaultIndexer(url, config) as indexer:
            return indexer.status()

    @app.post("/index", response_model=IndexStatus)
    def index(request: IndexRequest) -> IndexStatus:
        url = resolve_db(request.db_url)
        with manager.lock(url):
            manager.invalidate(url)  # the next query rebuilds against the new index
            with DefaultIndexer(url, config) as indexer:
                return indexer.index(force=request.force)

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        url = resolve_db(request.db_url)
        pipeline = manager.get(url)
        session_id = request.session_id or uuid.uuid4().hex
        _, memory = sessions.get(_session_key(url, session_id))
        result = pipeline.query(request.question, memory=memory)
        payload = result.model_dump()
        if request.max_rows is not None:
            payload["rows"] = payload["rows"][: request.max_rows]
        return QueryResponse(**payload, session_id=session_id)

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, db_url: str | None = Query(default=None)) -> dict:
        deleted = sessions.delete(_session_key(resolve_db(db_url), session_id))
        if not deleted:
            raise HTTPException(404, "Unknown session")
        return {"deleted": session_id}

    return app


def _session_key(db_url: str, session_id: str) -> str:
    """Sessions are scoped per database: reusing an id against another database starts
    a fresh conversation instead of mixing schemas."""
    return f"{hashlib.sha1(db_url.encode()).hexdigest()[:12]}::{session_id}"

"""DefaultIndexer: build, reuse, staleness, load — plus describer and LLM clients."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import IndexNotFoundError, LLMError
from sqlsage.core.registry import Registry
from sqlsage.core.types import ChatMessage
from sqlsage.generation.llm import OllamaClient, OpenAICompatibleClient
from sqlsage.index.indexer import DefaultIndexer, db_key, mask_url
from sqlsage.schema.describer import SchemaDescriber, extract_json_object
from tests.conftest import make_store_db
from tests.fakes import FakeLLM


@pytest.fixture
def indexer(store_url: str, index_config: SQLSageConfig) -> DefaultIndexer:
    ix = DefaultIndexer(store_url, index_config)
    yield ix
    ix.close()


# -- indexer -------------------------------------------------------------------------


def test_status_before_indexing(indexer: DefaultIndexer) -> None:
    status = indexer.status()
    assert not status.indexed
    assert status.stale
    assert status.current_hash
    with pytest.raises(IndexNotFoundError, match="sqlsage index"):
        indexer.load()


def test_index_builds_all_artifacts(indexer: DefaultIndexer) -> None:
    status = indexer.index()
    assert status.indexed
    assert not status.stale
    assert not status.reused
    assert status.tables == 4
    assert status.columns == 15
    assert status.documents == 4 + 15
    assert status.embedding_model == "hashing"
    files = {p.name for p in indexer.directory.iterdir()}
    assert {"manifest.json", "schema.json", "bm25.json", "fk_graph.json", "vectors.npy"} <= files
    manifest = json.loads((indexer.directory / "manifest.json").read_text())
    assert manifest["fk_edges"] == 3
    assert set(manifest["timings"]) >= {"sample_ms", "bm25_ms", "vector_ms", "graph_ms"}


def test_second_index_reuses(indexer: DefaultIndexer) -> None:
    first = indexer.index()
    second = indexer.index()
    assert second.reused
    assert second.schema_hash == first.schema_hash
    assert second.indexed_at == first.indexed_at
    forced = indexer.index(force=True)
    assert not forced.reused


def test_schema_change_marks_stale_and_reindexes(store_db: Path, indexer: DefaultIndexer) -> None:
    first = indexer.index()
    conn = sqlite3.connect(store_db)
    conn.execute("ALTER TABLE customers ADD COLUMN loyalty_tier TEXT")
    conn.commit()
    conn.close()

    status = indexer.status()
    assert status.stale
    assert status.stale_reason == "schema changed"

    rebuilt = indexer.index()
    assert not rebuilt.reused
    assert rebuilt.schema_hash != first.schema_hash
    assert rebuilt.columns == first.columns + 1


def test_data_change_does_not_trigger_reindex(store_db: Path, indexer: DefaultIndexer) -> None:
    indexer.index()
    conn = sqlite3.connect(store_db)
    conn.execute("INSERT INTO customers VALUES (5, 'Eve', NULL, 'France')")
    conn.commit()
    conn.close()
    assert not indexer.status().stale
    assert indexer.index().reused


def test_settings_change_marks_stale(store_url: str, index_config: SQLSageConfig) -> None:
    with DefaultIndexer(store_url, index_config) as ix:
        ix.index()
    changed = index_config.with_overrides({"index.samples_per_column": 2})
    with DefaultIndexer(store_url, changed) as ix:
        status = ix.status()
        assert status.stale
        assert status.stale_reason == "index settings changed"
        assert not ix.index().reused


def test_load_returns_working_indexes(indexer: DefaultIndexer) -> None:
    indexer.index()
    loaded = indexer.load()
    assert len(loaded.schema.tables) == 4
    assert loaded.schema.table("customers").column("country").known_values  # type: ignore[union-attr]
    assert len(loaded.documents) == 19
    assert loaded.bm25.search("customer country Germany", 1)[0].doc.id == (
        "column:customers.country"
    )
    assert loaded.vectors is not None
    assert loaded.vectors.search("product unit price", 1)[0].doc.table == "products"
    assert loaded.graph.shortest_path("customers", "products") is not None
    assert loaded.manifest["dialect"] == "sqlite"


def test_index_with_chroma_backend(store_url: str, index_config: SQLSageConfig) -> None:
    pytest.importorskip("chromadb")
    cfg = index_config.with_overrides({"index.vector_backend": "chroma"})
    with DefaultIndexer(store_url, cfg) as ix:
        ix.index()
        loaded = ix.load()
        assert loaded.vectors is not None
        assert loaded.vectors.backend == "chroma"
        assert loaded.vectors.search("product unit price", 1)[0].doc.table == "products"


def test_crash_before_manifest_leaves_no_index(
    indexer: DefaultIndexer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlsage.index import indexer as indexer_module

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(indexer_module.FKGraph, "save", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        indexer.index()
    assert not indexer.status().indexed


def test_index_with_descriptions(store_url: str, index_config: SQLSageConfig) -> None:
    cfg = index_config.with_overrides({"index.describe_with_llm": True})
    llm = FakeLLM(lambda msgs: '{"table": "A business table.", "columns": {}}')
    with DefaultIndexer(store_url, cfg, llm=llm) as ix:
        ix.index()
        assert len(llm.calls) == 4
        assert ix.load().schema.table("orders").description == "A business table."  # type: ignore[union-attr]
        ix.index(force=True)
        assert len(llm.calls) == 4  # description cache survives forced rebuilds


def test_registry_creates_indexer(store_url: str, index_config: SQLSageConfig) -> None:
    ix = Registry(load_entry_points=False).create(
        "indexer", "default", index_config, db_url=store_url
    )
    assert isinstance(ix, DefaultIndexer)
    ix.close()


def test_db_key_and_mask(tmp_path: Path) -> None:
    db = make_store_db(tmp_path / "My Store.db")
    key = db_key(f"sqlite:///{db.as_posix()}")
    assert key.startswith("My_Store-")
    assert key == db_key(f"sqlite:///{db.as_posix()}")
    pg = "postgresql://alice:s3cret@db.example.com:5432/sales"
    assert "s3cret" not in db_key(pg)
    assert "s3cret" not in mask_url(pg)
    assert db_key(pg) == db_key("postgresql+psycopg://alice:other@db.example.com:5432/sales")


# -- describer -------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        '{"table": "t", "columns": {"a": "b"}}',
        'Sure!\n```json\n{"table": "t", "columns": {"a": "b"}}\n```',
        'Here you go: {"table": "t", "columns": {"a": "b"}} Hope it helps.',
    ],
)
def test_extract_json_object(reply: str) -> None:
    assert extract_json_object(reply) == {"table": "t", "columns": {"a": "b"}}


def test_extract_json_object_garbage() -> None:
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2]") is None


def _store_schema(store_url: str):  # type: ignore[no-untyped-def]
    from sqlsage.execution.safe_executor import SafeExecutor
    from sqlsage.schema.introspect import introspect

    with SafeExecutor(store_url) as ex:
        return introspect(ex)


def test_describer_fills_and_caches(store_url: str, tmp_path: Path) -> None:
    def reply(messages: list[ChatMessage]) -> str:
        table = messages[-1].content.splitlines()[0].removeprefix("Table: ")
        return json.dumps(
            {"table": f"All {table}.", "columns": {"COUNTRY": "Country of residence"}}
        )

    llm = FakeLLM(reply)
    cache = tmp_path / "descriptions.json"
    described = SchemaDescriber(llm, cache).describe(_store_schema(store_url))
    customers = described.table("customers")
    assert customers is not None
    assert customers.description == "All customers."
    assert customers.column("country").description == "Country of residence"  # type: ignore[union-attr]
    assert len(llm.calls) == 4

    # A fresh describer reads the cache: no LLM calls.
    llm2 = FakeLLM([])
    SchemaDescriber(llm2, cache).describe(_store_schema(store_url))
    assert llm2.calls == []
    # A different model misses the cache.
    llm3 = FakeLLM(reply, model="other-model")
    SchemaDescriber(llm3, cache).describe(_store_schema(store_url))
    assert len(llm3.calls) == 4


def test_describer_keeps_existing_and_tolerates_bad_replies(store_url: str, tmp_path: Path) -> None:
    schema = _store_schema(store_url)
    schema.tables[0].description = "Written by a human."
    llm = FakeLLM(["not json"] + ['{"table": "machine"}'] * 3)
    described = SchemaDescriber(llm, tmp_path / "d.json").describe(schema)
    assert described.tables[0].description == "Written by a human."
    assert described.tables[1].description == "machine"


def test_describer_survives_llm_errors(store_url: str, tmp_path: Path) -> None:
    class FailingLLM(FakeLLM):
        def complete(self, *a: object, **k: object):  # type: ignore[no-untyped-def, override]
            raise LLMError("Ollama down")

    described = SchemaDescriber(FailingLLM(), tmp_path / "d.json").describe(
        _store_schema(store_url)
    )
    assert all(t.description is None for t in described.tables)


# -- LLM clients -------------------------------------------------------------------


def _client(handler) -> httpx.Client:  # type: ignore[no-untyped-def]
    return httpx.Client(transport=httpx.MockTransport(handler))


MESSAGES = [ChatMessage(role="user", content="hi")]


def test_ollama_request_and_response() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "m", "message": {"content": "SELECT 1"}, "prompt_eval_count": 5,
                  "eval_count": 3},
        )  # fmt: skip

    llm = OllamaClient(model="m", base_url="http://ollama:11434/", client=_client(handler))
    response = llm.complete(MESSAGES, temperature=0.3, stop=["```"])
    assert response.text == "SELECT 1"
    assert response.prompt_tokens == 5
    assert response.completion_tokens == 3
    assert seen["url"] == "http://ollama:11434/api/chat"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0.3
    assert body["options"]["stop"] == ["```"]
    assert body["options"]["num_ctx"] == 8192


def test_ollama_missing_model_message() -> None:
    llm = OllamaClient(
        model="nope:1b",
        base_url="http://x",
        client=_client(lambda r: httpx.Response(404, json={"error": "model 'nope:1b' not found"})),
    )
    with pytest.raises(LLMError, match="ollama pull nope:1b"):
        llm.complete(MESSAGES)


def test_ollama_unreachable_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    llm = OllamaClient(model="m", base_url="http://x", client=_client(handler), max_retries=0)
    with pytest.raises(LLMError, match="ollama serve"):
        llm.complete(MESSAGES)


def test_retries_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sqlsage.generation.llm.time.sleep", lambda _s: None)
    responses = [
        httpx.Response(503, text="busy"),
        httpx.Response(200, json={"message": {"content": "ok"}}),
    ]
    llm = OllamaClient(model="m", base_url="http://x", client=_client(lambda r: responses.pop(0)))
    assert llm.complete(MESSAGES).text == "ok"


def test_non_retryable_error_raises_immediately() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="bad request")

    llm = OllamaClient(model="m", base_url="http://x", client=_client(handler))
    with pytest.raises(LLMError, match="HTTP 400"):
        llm.complete(MESSAGES)
    assert len(calls) == 1


def test_openai_compatible_client() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "gpt", "choices": [{"message": {"content": "SELECT 2"}}],
                  "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
        )  # fmt: skip

    llm = OpenAICompatibleClient(
        model="gpt", base_url="http://llama:8080/v1", api_key="k", client=_client(handler)
    )
    response = llm.complete(MESSAGES, max_tokens=50)
    assert response.text == "SELECT 2"
    assert response.prompt_tokens == 7
    assert seen["url"] == "http://llama:8080/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["max_tokens"] == 50  # type: ignore[index]


def test_openai_compatible_bad_payload() -> None:
    llm = OpenAICompatibleClient(
        model="gpt", base_url="http://x/v1", client=_client(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(LLMError, match="Unexpected chat completion"):
        llm.complete(MESSAGES)


def test_llm_from_config_via_registry() -> None:
    cfg = SQLSageConfig().with_overrides({"llm.model": "llama3.1:8b"})
    llm = Registry(load_entry_points=False).create("llm", "ollama", cfg)
    assert isinstance(llm, OllamaClient)
    assert llm.model_name == "llama3.1:8b"

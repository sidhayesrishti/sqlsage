"""Phase 5: the CLI (Click) and the HTTP API (FastAPI)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from sqlsage.cli import cli
from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import LLMError
from sqlsage.core.pipeline import Pipeline
from sqlsage.core.registry import default_registry
from sqlsage.core.types import ChatMessage
from sqlsage.generation.prompts import EXPLAIN_SYSTEM
from sqlsage.memory.rewriter import REWRITE_SYSTEM
from tests.fakes import FakeLLM

#: Question -> SQL answered by the scripted model (shared by CLI and API tests).
ANSWERS = {
    "How many genres are there?": "SELECT COUNT(*) AS n FROM Genre",
    "How many media types are there?": "SELECT COUNT(*) AS n FROM MediaType",
    "List the genres": "SELECT Name FROM Genre",
    "Impossible question": "SELECT Nope FROM Genre",
}
#: Follow-up -> standalone rewrite.
REWRITES = {"and media types?": "How many media types are there?"}


def scripted_reply(messages: Sequence[ChatMessage]) -> str:
    system, user = messages[0].content, messages[-1].content
    if system == EXPLAIN_SYSTEM:
        return "Scripted explanation."
    if system == REWRITE_SYSTEM:
        latest = user.split("Latest question: ")[1].split("\n")[0]
        return REWRITES.get(latest, latest)
    match = re.search(r"### Question\n(.+?)(\n\n|$)", user, re.S)
    if match is None:
        return "OK"  # the evaluator's reachability check
    return f"```sql\n{ANSWERS[match.group(1).strip()]}\n```"


class ScriptedProvider(FakeLLM):
    """Registered as llm provider 'scripted' so the CLI can build it from config."""

    def __init__(self) -> None:
        super().__init__(scripted_reply, model="scripted")

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> ScriptedProvider:
        return cls()


default_registry().add("llm", "scripted", ScriptedProvider, replace=True)


@pytest.fixture
def cli_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  provider: scripted\n"
        f"index:\n  dir: {(tmp_path / 'index').as_posix()}\n  vector_backend: numpy\n"
        "embedding:\n  provider: hashing\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def run(cli_config: Path, clean_env: None) -> Any:
    runner = CliRunner()

    def invoke(*args: str, input: str | None = None) -> Any:
        return runner.invoke(cli, ["--config", str(cli_config), *args], input=input)

    return invoke


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_help_and_version() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("index", "query", "chat", "status", "eval", "serve"):
        assert command in result.output
    assert "0.1.0" in runner.invoke(cli, ["--version"]).output


def test_index_and_status(run: Any, chinook_url: str) -> None:
    empty = run("status")
    assert empty.exit_code == 0
    assert "No indexed databases" in empty.output

    first = run("index", chinook_url)
    assert first.exit_code == 0, first.output
    assert "Indexed in" in first.output
    again = run("index", chinook_url)
    assert "up to date" in again.output
    forced = run("index", chinook_url, "--force")
    assert "Indexed in" in forced.output

    listing = run("status")
    assert listing.exit_code == 0
    assert "11" in listing.output  # tables
    one = run("status", chinook_url)
    assert "up to date" in one.output


def test_query_command(run: Any, chinook_url: str) -> None:
    result = run("query", chinook_url, "How many genres are there?")
    assert result.exit_code == 0, result.output
    assert "SELECT COUNT(*) AS n FROM Genre" in result.output
    assert "25" in result.output
    assert "Scripted explanation." in result.output
    hidden = run("query", chinook_url, "How many genres are there?", "--hide-sql", "--no-explain")
    assert "SELECT" not in hidden.output
    assert "The result is n = 25." in hidden.output


def test_query_json_and_failure_exit_code(run: Any, chinook_url: str) -> None:
    result = run("query", chinook_url, "List the genres", "--json", "--row-limit", "5")
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["success"] is True
    assert payload["row_count"] == 5
    assert payload["truncated"] is True

    failed = run("query", chinook_url, "Impossible question", "--no-correction")
    assert failed.exit_code == 1
    assert "No answer" in failed.output
    assert "Nope" in failed.output


def test_query_errors_are_one_line(run: Any, tmp_path: Path) -> None:
    result = run("query", f"sqlite:///{tmp_path / 'missing.db'}", "anything")
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output
    bad = run("query", "mysql://u@h/db", "anything")
    assert bad.exit_code == 1
    assert "Error:" in bad.output


def test_chat_session(run: Any, chinook_url: str) -> None:
    script = "\n".join(
        [
            "/sql",
            "How many genres are there?",
            "and media types?",
            "/sql",
            "/history",
            "/schema",
            "/schema genre",
            "/schema nope",
            "/clear",
            "/history",
            "/help",
            "/bogus",
            "",
            "/quit",
        ]
    )
    result = run("chat", chinook_url, input=script + "\n")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Connected to" in out
    assert "No query yet." in out
    assert "25" in out
    assert "Interpreted as: How many media types are there?" in out
    assert "SELECT COUNT(*) AS n FROM MediaType" in out  # /sql after the follow-up
    assert "1. How many genres are there?" in out
    assert "2. How many media types are there?" in out
    assert "PlaylistTrack" in out  # /schema overview
    assert "CREATE TABLE Genre" in out  # /schema genre
    assert "No table named 'nope'" in out
    assert "Conversation cleared." in out
    assert "No conversation yet." in out
    assert "/schema [table]" in out  # help
    assert "Unknown command /bogus" in out


def test_chat_ends_on_eof(run: Any, chinook_url: str) -> None:
    result = run("chat", chinook_url, input="")
    assert result.exit_code == 0


def test_eval_command_linking_only(run: Any, chinook_db: Path, tmp_path: Path) -> None:
    dataset = tmp_path / "set.yaml"
    dataset.write_text(
        f"db_path: {chinook_db.as_posix()}\nexamples:\n"
        "  - question: How many genres are there?\n    sql: SELECT COUNT(*) FROM Genre\n"
        "  - question: List tracks with their genre\n"
        "    sql: SELECT t.Name, g.Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "reports"
    result = run(
        "eval", "--dataset", "custom", "--path", str(dataset), "--linking-only",
        "--ablation", "full", "--ablation", "bm25", "--output", str(out_dir),
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "| full |" in result.output
    assert "| bm25 |" in result.output
    reports = list(out_dir.glob("set-*/report.json"))
    assert len(reports) == 1


def test_eval_command_end_to_end(run: Any, chinook_db: Path, tmp_path: Path) -> None:
    dataset = tmp_path / "set.yaml"
    dataset.write_text(
        f"db_path: {chinook_db.as_posix()}\nexamples:\n"
        "  - question: How many genres are there?\n    sql: SELECT COUNT(*) FROM Genre\n",
        encoding="utf-8",
    )
    result = run("eval", "--dataset", "custom", "--path", str(dataset), "--output", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert "| full | 100.0% |" in result.output


def test_serve_command(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    captured: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: captured.update(app=app, **kw))
    result = run("serve", "--port", "9999")
    assert result.exit_code == 0, result.output
    assert captured["port"] == 9999
    assert captured["host"] == "127.0.0.1"
    assert captured["app"].title == "SQLSage"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


@pytest.fixture
def api_config(tmp_path: Path, chinook_url: str) -> SQLSageConfig:
    return SQLSageConfig().with_overrides(
        {
            "database.url": chinook_url,
            "llm.provider": "scripted",
            "index.dir": str(tmp_path / "index"),
            "index.vector_backend": "numpy",
            "embedding.provider": "hashing",
        }
    )


@pytest.fixture
def client(api_config: SQLSageConfig) -> Iterator[Any]:
    from fastapi.testclient import TestClient

    from sqlsage.api.app import create_app

    with TestClient(create_app(api_config)) as test_client:
        yield test_client


def test_health(client: Any) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


def test_index_and_status_endpoints(client: Any) -> None:
    before = client.get("/status").json()
    assert before["indexed"] is False
    assert before["stale_reason"] == "not indexed"
    built = client.post("/index", json={}).json()
    assert built["indexed"] is True
    assert built["reused"] is False
    assert built["tables"] == 11
    assert client.post("/index", json={}).json()["reused"] is True
    assert client.post("/index", json={"force": True}).json()["reused"] is False
    after = client.get("/status").json()
    assert after["stale"] is False


def test_query_with_session_follow_up(client: Any) -> None:
    first = client.post("/query", json={"question": "How many genres are there?"})
    assert first.status_code == 200
    body = first.json()
    assert body["success"] is True
    assert body["rows"] == [[25]]
    assert body["explanation"] == "Scripted explanation."
    session = body["session_id"]
    assert session

    follow = client.post("/query", json={"question": "and media types?", "session_id": session})
    data = follow.json()
    assert data["session_id"] == session
    assert data["standalone_question"] == "How many media types are there?"
    assert data["rows"] == [[5]]

    # A different session has no history, so no rewrite happens.
    other = client.post(
        "/query", json={"question": "How many genres are there?", "session_id": "x"}
    )
    assert other.json()["standalone_question"] == "How many genres are there?"


def test_query_max_rows_and_failure(client: Any) -> None:
    listed = client.post("/query", json={"question": "List the genres", "max_rows": 3}).json()
    assert listed["row_count"] == 25
    assert len(listed["rows"]) == 3
    failed = client.post("/query", json={"question": "Impossible question"})
    assert failed.status_code == 200  # a failed answer is a result, not an HTTP error
    assert failed.json()["success"] is False
    assert len(failed.json()["attempts"]) == 4


def test_delete_session(client: Any) -> None:
    session = client.post("/query", json={"question": "List the genres"}).json()["session_id"]
    assert client.delete(f"/sessions/{session}").status_code == 200
    assert client.delete(f"/sessions/{session}").status_code == 404


def test_request_validation(client: Any) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={}).status_code == 422


def test_error_mapping(client: Any, tmp_path: Path) -> None:
    missing = client.post(
        "/query", json={"question": "q", "db_url": f"sqlite:///{tmp_path / 'nope.db'}"}
    )
    assert missing.status_code == 400
    assert missing.json()["error"] == "DatabaseConnectionError"
    unsupported = client.get("/status", params={"db_url": "mysql://u@h/db"})
    assert unsupported.status_code == 400


def test_llm_errors_map_to_502(api_config: SQLSageConfig) -> None:
    from fastapi.testclient import TestClient

    from sqlsage.api.app import create_app

    def factory(cfg: SQLSageConfig, url: str) -> Pipeline:
        raise LLMError("model server down")

    with TestClient(create_app(api_config, pipeline_factory=factory)) as test_client:
        response = test_client.post("/query", json={"question": "q"})
    assert response.status_code == 502
    assert response.json()["detail"] == "model server down"


def test_db_url_restrictions(api_config: SQLSageConfig, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from sqlsage.api.app import create_app

    locked = api_config.with_overrides({"server.allow_request_db_url": False})
    with TestClient(create_app(locked)) as test_client:
        other = test_client.post("/query", json={"question": "q", "db_url": "sqlite:///other.db"})
        assert other.status_code == 403
        same = test_client.get("/status", params={"db_url": api_config.database.url})
        assert same.status_code == 200

    unconfigured = api_config.with_overrides({"database.url": None})
    with TestClient(create_app(unconfigured)) as test_client:
        assert test_client.post("/query", json={"question": "q"}).status_code == 400

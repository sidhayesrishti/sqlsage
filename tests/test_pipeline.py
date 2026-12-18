"""Phase 4: the self-correction loop and the end-to-end pipeline with a mock LLM."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import (
    LLMError,
    QueryExecutionError,
    QueryTimeoutError,
    SQLSageError,
)
from sqlsage.core.interfaces import QueryExecutor, SQLGenerator, SQLValidator
from sqlsage.core.pipeline import Pipeline
from sqlsage.core.types import (
    ChatMessage,
    ConversationTurn,
    ExecutionResult,
    GeneratedSQL,
    GenerationRequest,
    IssueKind,
    SchemaInfo,
    SchemaSubset,
    ValidationIssue,
    ValidationResult,
)
from sqlsage.correction import CorrectionLoop
from sqlsage.execution import SafeExecutor
from sqlsage.generation import ExampleStore, LLMGenerator, ResultExplainer
from sqlsage.generation.explainer import EMPTY_RESULT_EXPLANATION
from sqlsage.generation.prompts import EXPLAIN_SYSTEM
from sqlsage.index.indexer import DefaultIndexer, LoadedIndex
from sqlsage.linking import DefaultLinker
from sqlsage.memory.rewriter import REWRITE_SYSTEM
from sqlsage.validation import DefaultValidator
from tests.fakes import FakeLLM
from tests.test_linking import FixedRetriever

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def sql_reply(sql: str) -> str:
    return f"Here is the query:\n```sql\n{sql}\n```"


class ScriptedLLM(FakeLLM):
    """Answers generation prompts from a script and explanation prompts with a fixed text."""

    def __init__(
        self,
        replies: Sequence[str],
        explanation: str = "Explained.",
        rewrites: Sequence[str] = (),
    ) -> None:
        self.script = list(replies)
        self.explanation = explanation
        self.rewrites = list(rewrites)
        super().__init__(self._reply)

    def _reply(self, messages: Sequence[ChatMessage]) -> str:
        if messages[0].content == EXPLAIN_SYSTEM:
            return self.explanation
        if messages[0].content == REWRITE_SYSTEM:
            if self.rewrites:
                return self.rewrites.pop(0)
            latest = messages[1].content.split("Latest question: ")[1]
            return latest.split("\n")[0]  # echo: "already standalone"
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of SQL replies")
        return self.script.pop(0)

    @property
    def generation_prompts(self) -> list[str]:
        return [
            c[1].content for c in self.calls if c[0].content not in (EXPLAIN_SYSTEM, REWRITE_SYSTEM)
        ]

    @property
    def rewrite_calls(self) -> int:
        return sum(c[0].content == REWRITE_SYSTEM for c in self.calls)

    @property
    def explanation_calls(self) -> int:
        return sum(c[0].content == EXPLAIN_SYSTEM for c in self.calls)


@pytest.fixture(scope="module")
def chinook_index(
    chinook_db: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[SQLSageConfig, str, LoadedIndex]:
    cfg = SQLSageConfig()
    cfg.index.dir = str(tmp_path_factory.mktemp("pipeline-index"))
    cfg.embedding.provider = "hashing"
    cfg.index.vector_backend = "numpy"
    url = f"sqlite:///{chinook_db}"
    with DefaultIndexer(url, cfg) as indexer:
        indexer.index()
        return cfg, url, indexer.load()


@pytest.fixture
def make_pipeline(
    chinook_index: tuple[SQLSageConfig, str, LoadedIndex],
) -> Iterator[Callable[..., Pipeline]]:
    """Pipeline over synthetic Chinook with a fixed retriever (deterministic linking)."""
    cfg0, url, index = chinook_index
    created: list[Pipeline] = []

    def build(
        llm: FakeLLM,
        tables: Sequence[str] = ("Track",),
        overrides: dict[str, object] | None = None,
        examples: ExampleStore | None = None,
    ) -> Pipeline:
        cfg = cfg0.with_overrides({"retrieval.max_tables": len(tables), **(overrides or {})})
        executor = SafeExecutor(url, row_limit=cfg.execution.row_limit)
        retriever = FixedRetriever(index, [f"table:{t}" for t in tables])
        linker = DefaultLinker(index, cfg.retrieval, retriever=retriever)
        pipeline = Pipeline(
            config=cfg,
            executor=executor,
            linker=linker,
            generator=LLMGenerator(llm),
            validator=DefaultValidator.from_config(cfg, executor=executor),
            examples=examples if examples is not None else ExampleStore.from_config(cfg.generation),
            explainer=ResultExplainer(llm if cfg.generation.explain_results else None),
            llm=llm,
        )
        created.append(pipeline)
        return pipeline

    yield build
    for p in created:
        p.close()


# ---------------------------------------------------------------------------
# end-to-end
# ---------------------------------------------------------------------------


def test_first_try_success(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) AS n FROM Track")], "There are many tracks.")
    result = make_pipeline(llm).query("How many tracks are there?")
    assert result.success
    assert result.sql == "SELECT COUNT(*) AS n FROM Track"
    assert result.columns == ["n"]
    assert result.row_count == 1
    assert result.rows[0][0] > 1000
    assert not result.empty
    assert result.explanation == "There are many tracks."
    assert len(result.attempts) == 1
    assert result.correction_attempts == 0
    assert result.attempts[0].stage == "done"
    assert result.schema_tables == ["Track"]
    assert {"link", "examples", "generate", "validate", "execute", "explain", "total"} <= set(
        result.stage_latency_ms
    )
    assert result.error is None


def test_unknown_column_widens_schema_then_succeeds(
    make_pipeline: Callable[..., Pipeline],
) -> None:
    llm = ScriptedLLM(
        [
            # Genre is not in the linked subset, so the model guesses a column.
            sql_reply("SELECT Name FROM Track WHERE Genre = 'Jazz'"),
            sql_reply(
                "SELECT t.Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId "
                "WHERE g.Name = 'Jazz'"
            ),
        ]
    )
    # No value in the question, so linking has no reason to include Genre.
    result = make_pipeline(llm).query("Which tracks belong to my favourite style?")
    assert result.success
    assert len(result.attempts) == 2
    first, second = result.attempts
    assert first.stage == "validate"
    assert not first.ok
    assert first.widened_schema
    assert "Genre" in (first.error or "")
    assert second.ok
    assert result.schema_tables == ["Track"]  # what linking chose ...
    assert result.widened_tables == ["Genre"]  # ... and what widening added
    assert result.schema_tokens > 0

    first_prompt, retry_prompt = llm.generation_prompts
    assert "CREATE TABLE Genre" not in first_prompt
    assert "CREATE TABLE Genre" in retry_prompt  # the widened schema reached the model
    assert "### Previous attempts that failed" in retry_prompt
    assert "SELECT Name FROM Track WHERE Genre = 'Jazz'" in retry_prompt


def test_reply_without_sql_is_retried(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM(["I'm not sure what you mean.", sql_reply("SELECT COUNT(*) FROM Track")])
    result = make_pipeline(llm).query("How many tracks?")
    assert result.success
    assert [a.stage for a in result.attempts] == ["generate", "done"]
    assert result.attempts[0].sql == ""
    assert "```sql code block" in llm.generation_prompts[1]


def test_unsafe_sql_is_rejected_and_data_untouched(
    make_pipeline: Callable[..., Pipeline],
) -> None:
    llm = ScriptedLLM([sql_reply("DELETE FROM Track"), sql_reply("SELECT COUNT(*) FROM Track")])
    pipeline = make_pipeline(llm)
    before = pipeline.executor.execute("SELECT COUNT(*) FROM Track").rows[0][0]
    result = pipeline.query("Remove all tracks")
    assert result.success
    assert result.attempts[0].stage == "validate"
    assert "DELETE" in (result.attempts[0].error or "")
    assert pipeline.executor.execute("SELECT COUNT(*) FROM Track").rows[0][0] == before
    assert result.rows[0][0] == before


def test_all_attempts_fail(make_pipeline: Callable[..., Pipeline]) -> None:
    bad = sql_reply("SELECT Nope FROM Track")
    llm = ScriptedLLM([bad] * 4)
    result = make_pipeline(llm).query("q")
    assert not result.success
    assert len(result.attempts) == 4  # 1 + max_retries (3)
    assert result.sql == "SELECT Nope FROM Track"
    assert "after 4 attempts" in (result.error or "")
    assert "Nope" in (result.error or "")
    assert result.explanation is None
    assert llm.explanation_calls == 0
    # From the second repeat on, the model is told it is repeating itself.
    assert "same query as attempt 1" in llm.generation_prompts[2]


def test_correction_disabled_means_single_attempt(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT Nope FROM Track")])
    result = make_pipeline(llm, overrides={"correction.enabled": False}).query("q")
    assert not result.success
    assert len(result.attempts) == 1
    assert not result.attempts[0].widened_schema


def test_empty_result_is_flagged_not_invented(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM(
        [sql_reply("SELECT Name FROM Genre WHERE Name = 'Polka'")],
        explanation="There are three Polka genres.",  # must never be used
    )
    result = make_pipeline(llm, tables=("Genre",)).query("Which genres are Polka?")
    assert result.success
    assert result.empty
    assert result.row_count == 0
    assert result.explanation == EMPTY_RESULT_EXPLANATION
    assert llm.explanation_calls == 0


def test_row_limit_truncates(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT Name FROM Track")])
    result = make_pipeline(llm, overrides={"execution.row_limit": 7}).query("All tracks")
    assert result.row_count == 7
    assert result.truncated


def test_explanations_can_be_disabled(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) AS n FROM Genre")])
    pipeline = make_pipeline(
        llm, tables=("Genre",), overrides={"generation.explain_results": False}
    )
    result = pipeline.query("How many genres?")
    assert result.explanation == "The result is n = 25."
    assert llm.explanation_calls == 0


def test_few_shot_examples_and_history_reach_the_prompt(
    make_pipeline: Callable[..., Pipeline],
) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) FROM Track")])
    history = [
        ConversationTurn(
            question=f"q{i}", standalone_question=f"Earlier question {i}", sql="SELECT 1"
        )
        for i in range(8)
    ]
    make_pipeline(llm).query("Which customer placed the most orders?", history=history)
    prompt = llm.generation_prompts[0]
    assert "### Examples of similar questions" in prompt
    assert "Which customer placed the most orders?\n```sql" not in prompt.split("### Question")[0]
    # Only the last memory.max_turns (5) turns are included.
    assert "Earlier question 7" in prompt
    assert "Earlier question 3" in prompt
    assert "Earlier question 2" not in prompt


def test_few_shot_and_memory_can_be_disabled(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) FROM Track")])
    pipeline = make_pipeline(llm, overrides={"generation.few_shot": False, "memory.enabled": False})
    turn = ConversationTurn(question="a", standalone_question="Earlier", sql="SELECT 1")
    result = pipeline.query("Which customer placed the most orders?", history=[turn])
    assert result.success
    prompt = llm.generation_prompts[0]
    assert "### Examples" not in prompt
    assert "### Conversation" not in prompt


def test_standalone_question_is_used_for_linking_and_generation(
    make_pipeline: Callable[..., Pipeline],
) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) FROM Track")])
    result = make_pipeline(llm).query("and how many?", standalone_question="How many tracks?")
    assert result.question == "and how many?"
    assert result.standalone_question == "How many tracks?"
    assert "### Question\nHow many tracks?" in llm.generation_prompts[0]


def test_full_schema_strategy(make_pipeline: Callable[..., Pipeline]) -> None:
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) FROM Genre")])
    result = make_pipeline(llm, overrides={"retrieval.strategy": "full"}).query("How many genres?")
    assert result.success
    assert len(result.schema_tables) == 11
    assert "CREATE TABLE PlaylistTrack" in llm.generation_prompts[0]


def test_empty_question_rejected(make_pipeline: Callable[..., Pipeline]) -> None:
    with pytest.raises(SQLSageError, match="Empty question"):
        make_pipeline(ScriptedLLM([])).query("   ")


def test_pipeline_from_config_indexes_and_queries(chinook_db: Path, tmp_path: Path) -> None:
    cfg = SQLSageConfig().with_overrides(
        {
            "index.dir": str(tmp_path / "idx"),
            "embedding.provider": "hashing",
            "index.vector_backend": "numpy",
        }
    )
    llm = ScriptedLLM([sql_reply("SELECT COUNT(*) AS n FROM Genre")], "There are 25 genres.")
    with Pipeline.from_config(cfg, f"sqlite:///{chinook_db}", llm=llm) as pipeline:
        assert pipeline.index_status is not None
        assert pipeline.index_status.indexed
        assert not pipeline.index_status.reused
        assert len(pipeline.schema.tables) == 11
        result = pipeline.query("How many music genres are there?")
    assert result.success
    assert result.rows == [[25]]
    assert result.explanation == "There are 25 genres."

    # Second construction reuses the index; auto_index=False only reads status.
    with Pipeline.from_config(cfg, f"sqlite:///{chinook_db}", llm=ScriptedLLM([])) as again:
        assert again.index_status is not None
        assert again.index_status.reused
    with Pipeline.from_config(
        cfg, f"sqlite:///{chinook_db}", llm=ScriptedLLM([]), auto_index=False
    ) as status_only:
        assert status_only.index_status is not None
        assert not status_only.index_status.stale


def test_pipeline_from_config_errors(tmp_path: Path) -> None:
    with pytest.raises(SQLSageError, match="No database URL"):
        Pipeline.from_config(SQLSageConfig(), llm=ScriptedLLM([]))
    cfg = SQLSageConfig().with_overrides({"index.dir": str(tmp_path)})
    with pytest.raises(SQLSageError):
        Pipeline.from_config(cfg, f"sqlite:///{tmp_path / 'missing.db'}", llm=ScriptedLLM([]))


# ---------------------------------------------------------------------------
# correction loop in isolation (stubs for each stage)
# ---------------------------------------------------------------------------


class StubGenerator(SQLGenerator):
    def __init__(self, outputs: Sequence[str | Exception]) -> None:
        self.outputs = list(outputs)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GeneratedSQL:
        self.requests.append(request)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return GeneratedSQL(sql=out, raw_response=out)


class StubValidator(SQLValidator):
    def __init__(self, issues: dict[str, ValidationIssue] | None = None) -> None:
        self.issues = issues or {}

    def validate(self, sql: str, schema: SchemaInfo) -> ValidationResult:
        issue = self.issues.get(sql)
        return ValidationResult(ok=issue is None, sql=sql, issues=[issue] if issue else [])


class StubExecutor(QueryExecutor):
    def __init__(self, errors: dict[str, Exception] | None = None) -> None:
        self.errors = errors or {}
        self.executed: list[str] = []

    @property
    def dialect(self) -> str:
        return "sqlite"

    def execute(self, sql: str, *, row_limit: int | None = None) -> ExecutionResult:
        self.executed.append(sql)
        if sql in self.errors:
            raise self.errors[sql]
        return ExecutionResult(columns=["n"], rows=[[1]], row_count=1)

    def explain(self, sql: str) -> None:
        return None

    def close(self) -> None:
        return None


class StubLinker:
    def __init__(self) -> None:
        self.widen_calls: list[list[str]] = []

    def widen(self, subset: SchemaSubset, missing: Sequence[str]) -> SchemaSubset:
        self.widen_calls.append(list(missing))
        return subset.model_copy(update={"ddl": subset.ddl + f"\n-- +{','.join(missing)}"})


SCHEMA = SchemaInfo(dialect="sqlite", tables=[])


def loop_request(full: bool = False) -> GenerationRequest:
    subset = SchemaSubset(tables=[], ddl="-- schema", token_estimate=1, is_full_schema=full)
    return GenerationRequest(question="q", dialect="sqlite", schema_subset=subset)


def test_loop_execution_error_then_success() -> None:
    executor = StubExecutor({"SELECT bad": QueryExecutionError("division by zero")})
    generator = StubGenerator(["SELECT bad", "SELECT good"])
    loop = CorrectionLoop(generator, StubValidator(), executor)
    outcome = loop.run(loop_request(), SCHEMA)
    assert outcome.success
    assert outcome.sql == "SELECT good"
    assert [a.stage for a in outcome.attempts] == ["execute", "done"]
    assert generator.requests[1].feedback[0].stage == "execution"
    assert generator.requests[1].feedback[0].error == "division by zero"
    assert {"generate", "validate", "execute"} <= set(outcome.timings)


def test_loop_timeout_hint() -> None:
    executor = StubExecutor({"SELECT slow": QueryTimeoutError("Query timed out")})
    generator = StubGenerator(["SELECT slow", "SELECT fast"])
    outcome = CorrectionLoop(generator, StubValidator(), executor).run(loop_request(), SCHEMA)
    assert outcome.success
    assert "simpler or more selective" in (outcome.attempts[0].error or "")


def test_loop_runtime_unknown_column_widens() -> None:
    executor = StubExecutor({"SELECT x": QueryExecutionError("no such column: Foo")})
    linker = StubLinker()
    generator = StubGenerator(["SELECT x", "SELECT y"])
    outcome = CorrectionLoop(generator, StubValidator(), executor, linker).run(  # type: ignore[arg-type]
        loop_request(), SCHEMA
    )
    assert linker.widen_calls == [["Foo"]]
    assert outcome.attempts[0].widened_schema
    assert "+Foo" in generator.requests[1].schema_subset.ddl
    assert "widen" in outcome.timings


def test_loop_llm_error_stops_immediately() -> None:
    generator = StubGenerator([LLMError("connection refused"), "SELECT never"])
    outcome = CorrectionLoop(generator, StubValidator(), StubExecutor()).run(loop_request(), SCHEMA)
    assert not outcome.success
    assert len(outcome.attempts) == 1
    assert outcome.error == "LLM error: connection refused"
    assert len(generator.outputs) == 1  # no retry


def test_loop_widening_rules() -> None:
    issue = ValidationIssue(
        kind=IssueKind.UNKNOWN_TABLE, message="no table Songs", identifier="Songs"
    )
    ambiguous = ValidationIssue(kind=IssueKind.AMBIGUOUS_COLUMN, message="amb", identifier="Name")
    validator = StubValidator({"SELECT a": issue, "SELECT b": ambiguous})

    # Full-schema subsets are never widened.
    linker = StubLinker()
    loop = CorrectionLoop(
        StubGenerator(["SELECT a", "SELECT ok"]), validator, StubExecutor(), linker
    )  # type: ignore[arg-type]
    outcome = loop.run(loop_request(full=True), SCHEMA)
    assert outcome.success
    assert linker.widen_calls == []

    # widen_on_unknown=False disables it; ambiguity never triggers it.
    loop = CorrectionLoop(
        StubGenerator(["SELECT a", "SELECT b", "SELECT ok"]), validator, StubExecutor(), linker,  # type: ignore[arg-type]
        widen_on_unknown=False,
    )  # fmt: skip
    assert loop.run(loop_request(), SCHEMA).success
    assert linker.widen_calls == []

    loop = CorrectionLoop(
        StubGenerator(["SELECT b", "SELECT ok"]), validator, StubExecutor(), linker
    )  # type: ignore[arg-type]
    assert loop.run(loop_request(), SCHEMA).success
    assert linker.widen_calls == []


def test_loop_respects_max_retries() -> None:
    issue = ValidationIssue(kind=IssueKind.PARSE, message="bad")
    generator = StubGenerator(["SELECT a"] * 10)
    loop = CorrectionLoop(
        generator, StubValidator({"SELECT a": issue}), StubExecutor(), max_retries=1
    )
    outcome = loop.run(loop_request(), SCHEMA)
    assert len(outcome.attempts) == 2
    assert outcome.error == "bad"
    assert loop.max_attempts == 2
    assert (
        CorrectionLoop(generator, StubValidator(), StubExecutor(), enabled=False).max_attempts == 1
    )


def test_loop_uses_validated_sql_for_execution() -> None:
    class Transpiling(StubValidator):
        def validate(self, sql: str, schema: SchemaInfo) -> ValidationResult:
            return ValidationResult(ok=True, sql=sql.replace("TOP 1 ", "") + " LIMIT 1")

    executor = StubExecutor()
    outcome = CorrectionLoop(StubGenerator(["SELECT TOP 1 a"]), Transpiling(), executor).run(
        loop_request(), SCHEMA
    )
    assert executor.executed == ["SELECT a LIMIT 1"]
    assert outcome.sql == "SELECT a LIMIT 1"


# ---------------------------------------------------------------------------
# conversation memory
# ---------------------------------------------------------------------------


def test_conversation_memory_rewrites_follow_ups(make_pipeline: Callable[..., Pipeline]) -> None:
    from sqlsage.memory import ConversationMemory

    llm = ScriptedLLM(
        [
            sql_reply("SELECT COUNT(*) FROM Track"),
            sql_reply("SELECT COUNT(*) FROM Track WHERE Milliseconds > 300000"),
        ],
        rewrites=["How many tracks are longer than 5 minutes?"],
    )
    pipeline = make_pipeline(llm)
    memory = ConversationMemory(max_turns=5)
    first = pipeline.query("How many tracks are there?", memory=memory)
    assert first.standalone_question == "How many tracks are there?"
    assert llm.rewrite_calls == 0  # first turn: nothing to resolve
    assert "rewrite" not in first.stage_latency_ms

    second = pipeline.query("and longer than 5 minutes?", memory=memory)
    assert llm.rewrite_calls == 1
    assert second.question == "and longer than 5 minutes?"
    assert second.standalone_question == "How many tracks are longer than 5 minutes?"
    assert "rewrite" in second.stage_latency_ms
    prompt = llm.generation_prompts[1]
    assert "### Question\nHow many tracks are longer than 5 minutes?" in prompt
    assert "### Conversation so far" in prompt
    assert "SELECT COUNT(*) FROM Track\n```" in prompt
    assert [t.standalone_question for t in memory.turns] == [
        "How many tracks are there?",
        "How many tracks are longer than 5 minutes?",
    ]
    assert memory.turns[1].sql == "SELECT COUNT(*) FROM Track WHERE Milliseconds > 300000"


def test_failed_turns_are_remembered_without_sql(make_pipeline: Callable[..., Pipeline]) -> None:
    from sqlsage.memory import ConversationMemory

    llm = ScriptedLLM([sql_reply("SELECT Nope FROM Track")])
    memory = ConversationMemory()
    pipeline = make_pipeline(llm, overrides={"correction.enabled": False})
    assert not pipeline.query("q1", memory=memory).success
    assert memory.turns[0].sql is None


def test_memory_disabled_ignores_conversation(make_pipeline: Callable[..., Pipeline]) -> None:
    from sqlsage.memory import ConversationMemory

    llm = ScriptedLLM([sql_reply("SELECT 1"), sql_reply("SELECT 2")])
    memory = ConversationMemory()
    pipeline = make_pipeline(llm, overrides={"memory.enabled": False})
    pipeline.query("first", memory=memory)
    pipeline.query("and then?", memory=memory)
    assert llm.rewrite_calls == 0
    assert len(memory) == 0
    assert "### Conversation" not in llm.generation_prompts[1]

"""Phase 4: SQL extraction, prompts, few-shot examples, generator and explainer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sqlsage.core.config import GenerationConfig, SQLSageConfig
from sqlsage.core.errors import ConfigError, LLMError, SQLExtractionError
from sqlsage.core.registry import default_registry
from sqlsage.core.types import (
    ChatMessage,
    ConversationTurn,
    CorrectionFeedback,
    ExecutionResult,
    FewShotExample,
    GenerationRequest,
    SchemaSubset,
)
from sqlsage.execution import SafeExecutor
from sqlsage.generation import ExampleStore, LLMGenerator, ResultExplainer, extract_sql
from sqlsage.generation.examples import question_tokens
from sqlsage.generation.explainer import EMPTY_RESULT_EXPLANATION, template_explanation
from sqlsage.generation.prompts import (
    EXPLAIN_SYSTEM,
    FIX_INSTRUCTION,
    explanation_messages,
    generation_messages,
    system_prompt,
)
from tests.fakes import FakeLLM

REPO = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# SQL extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("Here you go:\n```sql\nSELECT a\nFROM t\n```\nThis counts rows.", "SELECT a\nFROM t"),
        ("```SQL\nselect a from t\n```", "select a from t"),
        ("```sqlite\nSELECT a FROM t\n```", "SELECT a FROM t"),
        ("```\nSELECT a FROM t\n```", "SELECT a FROM t"),
        # several blocks: the last SQL block is the final answer
        ("First try:\n```sql\nSELECT 1\n```\nBetter:\n```sql\nSELECT 2\n```", "SELECT 2"),
        # a non-SQL fenced block is ignored
        ("```text\nnot sql\n```\n```sql\nSELECT 3\n```", "SELECT 3"),
        # reasoning models
        ("<think>Maybe SELECT x FROM y?</think>\n```sql\nSELECT 4\n```", "SELECT 4"),
        ("<think>unterminated reasoning SELECT nope", None),
        # truncated output: fence never closed
        ("```sql\nSELECT a\nFROM t\nWHERE b = 1", "SELECT a\nFROM t\nWHERE b = 1"),
        # no fence
        ("SELECT a FROM t WHERE x = 1; -- done", "SELECT a FROM t WHERE x = 1"),
        ("The query is: SELECT a FROM t; it returns a.", "SELECT a FROM t"),
        ("SQL: SELECT a FROM t", "SELECT a FROM t"),
        ("I will select rows.\n\nselect name\nfrom t", "select name\nfrom t"),
        ("SELECT a\n\nFROM t\n\nThat is the answer.", "SELECT a\nFROM t"),
        ("WITH x AS (SELECT 1 AS a) SELECT a FROM x", "WITH x AS (SELECT 1 AS a) SELECT a FROM x"),
        # comment-only lines around the query are trimmed
        ("```sql\n-- top tracks\nSELECT a FROM t\n-- end\n```", "SELECT a FROM t"),
        ("```sql\n(SELECT 1) UNION (SELECT 2)\n```", "(SELECT 1) UNION (SELECT 2)"),
        # a non-query SQL block is passed on for the validator to reject with a reason
        ("```sql\nDELETE FROM t\n```", "DELETE FROM t"),
        ("```sql\nDELETE FROM t\n```\n```sql\nSELECT 1\n```", "SELECT 1"),
        ("```\nDELETE FROM t\n```", None),
    ],
)
def test_extract_sql(reply: str, expected: str | None) -> None:
    if expected is None:
        with pytest.raises(SQLExtractionError):
            extract_sql(reply)
    else:
        assert extract_sql(reply) == expected


@pytest.mark.parametrize(
    "reply", ["", "   ", "I don't know which table to use.", "I would select the customers."]
)
def test_extract_sql_failures_keep_raw_reply(reply: str) -> None:
    with pytest.raises(SQLExtractionError) as info:
        extract_sql(reply)
    assert info.value.raw_response == reply


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def make_request(**kwargs: object) -> GenerationRequest:
    subset = SchemaSubset(tables=[], ddl="CREATE TABLE t (\n  a INTEGER\n);", token_estimate=8)
    return GenerationRequest(
        question="How many rows are in t?", dialect="sqlite", schema_subset=subset, **kwargs
    )


def test_system_prompt_names_dialect() -> None:
    sqlite = system_prompt("sqlite")
    assert "SQLite" in sqlite
    assert "strftime" in sqlite
    pg = system_prompt("postgres")
    assert "PostgreSQL" in pg
    assert "ILIKE" in pg
    assert "duckdb" in system_prompt("duckdb")
    assert "```sql" in sqlite
    assert "question value:" in sqlite


def test_user_prompt_minimal() -> None:
    messages = generation_messages(make_request())
    assert [m.role for m in messages] == ["system", "user"]
    user = messages[1].content
    assert user.startswith("### Database schema (SQLite)\n\n```sql\nCREATE TABLE t")
    assert user.endswith("### Question\nHow many rows are in t?")
    assert "Examples" not in user
    assert "Conversation" not in user
    assert "Previous attempts" not in user


def test_user_prompt_full_sections_in_order() -> None:
    request = make_request(
        examples=[FewShotExample(question="How many users?", sql="SELECT COUNT(*) FROM users")],
        history=[
            ConversationTurn(
                question="and in 2020?",
                standalone_question="How many rows in 2020?",
                sql="SELECT 1",
            )
        ],
        feedback=[
            CorrectionFeedback(
                failed_sql="SELECT b FROM t", error="no column b", stage="validation"
            ),
            CorrectionFeedback(failed_sql="", error="No SQL query found", stage="generate"),
        ],
    )
    user = generation_messages(request)[1].content
    order = [
        user.index("### Database schema"),
        user.index("### Examples"),
        user.index("### Conversation so far"),
        user.index("### Question"),
        user.index("### Previous attempts"),
    ]
    assert order == sorted(order)
    assert "Question: How many users?\n```sql\nSELECT COUNT(*) FROM users\n```" in user
    assert "Question: How many rows in 2020?" in user  # standalone form, not "and in 2020?"
    assert "Attempt 1 (validation error):\n```sql\nSELECT b FROM t\n```\nError: no column b" in user
    assert "Attempt 2 (generate error):\nError: No SQL query found" in user
    assert user.endswith(FIX_INSTRUCTION)


def test_explanation_prompt_mentions_truncation() -> None:
    result = ExecutionResult(
        columns=["name", "n"], rows=[[f"x|{i}", i] for i in range(30)], row_count=30, truncated=True
    )
    messages = explanation_messages("q?", "SELECT 1", result, max_rows=5)
    assert messages[0].content == EXPLAIN_SYSTEM
    user = messages[1].content
    assert "| name | n |" in user
    assert "| x\\|0 | 0 |" in user  # pipes escaped
    assert "x\\|5" not in user  # only max_rows rows
    assert "Only the first 5 rows" in user
    assert "truncated by the row limit" in user


# ---------------------------------------------------------------------------
# few-shot examples
# ---------------------------------------------------------------------------


def test_question_tokens_keep_structure_words() -> None:
    assert question_tokens("Which artist has the MOST albums, top 5?") == [
        "artist", "has", "most", "album", "top", "<num>",
    ]  # fmt: skip
    assert "never" in question_tokens("customers who never ordered")


def test_builtin_bank_retrieval_by_question_shape() -> None:
    store = ExampleStore.builtin()
    assert len(store) >= 20
    top = store.search("Which artists never released an album?", 1)
    assert "never" in top[0].question
    most = store.search("Which artist has the most tracks?", 3)
    assert any("most" in e.question for e in most)
    assert store.search("zzz qqq", 3) == []
    assert store.search("anything", 0) == []


def test_examples_filtered_by_dialect() -> None:
    store = ExampleStore.builtin()
    question = "How many people were hired in each year?"
    sqlite = store.search(question, 5, dialect="sqlite")
    pg = store.search(question, 5, dialect="postgres")
    assert any("strftime" in e.sql for e in sqlite)
    assert not any("EXTRACT" in e.sql for e in sqlite)
    assert any("EXTRACT" in e.sql for e in pg)


def test_examples_filtered_by_db_and_identical_question_excluded() -> None:
    store = ExampleStore(
        [
            FewShotExample(question="How many tracks per genre?", sql="SELECT 1", db_id="music"),
            FewShotExample(question="How many orders per genre?", sql="SELECT 2", db_id="shop"),
            FewShotExample(question="How many items per genre?", sql="SELECT 3"),
        ]
    )
    music = store.search("How many albums per genre?", 5, db_id="music")
    assert [e.sql for e in music] == ["SELECT 1", "SELECT 3"]
    # db_id unknown to the bank: no filtering
    assert len(store.search("How many albums per genre?", 5, db_id="other")) == 3
    # the test question itself is never returned (no leakage in evaluation)
    leaked = store.search("how many tracks per genre", 5)
    assert "SELECT 1" not in [e.sql for e in leaked]


def test_example_bank_files(tmp_path: Path) -> None:
    data = [{"question": "Count users", "sql": "SELECT COUNT(*) FROM users"}]
    json_path = tmp_path / "bank.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    assert len(ExampleStore.from_file(json_path)) == 1
    yaml_path = tmp_path / "bank.yaml"
    yaml_path.write_text("- question: Count users\n  sql: SELECT 1\n", encoding="utf-8")
    assert ExampleStore.from_file(yaml_path).examples[0].sql == "SELECT 1"

    bad = tmp_path / "bad.yaml"
    bad.write_text("question: not a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="expected a list"):
        ExampleStore.from_file(bad)
    bad.write_text("- question: missing sql\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid example"):
        ExampleStore.from_file(bad)
    bad.write_text("- [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid"):
        ExampleStore.from_file(bad)
    with pytest.raises(ConfigError, match="Cannot read"):
        ExampleStore.from_file(tmp_path / "missing.yaml")


def test_example_store_from_config(tmp_path: Path) -> None:
    assert ExampleStore.from_config(GenerationConfig(few_shot=False)) is None
    assert ExampleStore.from_config(GenerationConfig(few_shot_k=0)) is None
    assert len(ExampleStore.from_config(GenerationConfig())) == len(ExampleStore.builtin())  # type: ignore[arg-type]
    path = tmp_path / "b.yaml"
    path.write_text("- question: q\n  sql: SELECT 1\n", encoding="utf-8")
    custom = ExampleStore.from_config(GenerationConfig(examples_path=str(path)))
    assert custom is not None
    assert len(custom) == 1


def test_bundled_example_banks_execute(chinook_db: Path) -> None:
    """Every example query in the shipped banks must actually run."""
    chinook = ExampleStore.from_file(REPO / "examples" / "chinook_examples.yaml")
    assert all(e.db_id == "chinook" for e in chinook.examples)
    with SafeExecutor(f"sqlite:///{chinook_db}") as executor:
        for example in chinook.examples:
            executor.execute(example.sql)  # raises on any error
    import sqlglot

    for example in ExampleStore.builtin().examples:
        sqlglot.parse_one(example.sql, read=example.dialect or "postgres")
        if example.dialect is None:
            sqlglot.parse_one(example.sql, read="sqlite")


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------


def test_generator_prompts_llm_and_extracts_sql() -> None:
    llm = FakeLLM(["Sure.\n```sql\nSELECT COUNT(*) FROM t;\n```"])
    generator = LLMGenerator(llm, temperature=0.0, max_tokens=128)
    generated = generator.generate(make_request())
    assert generated.sql == "SELECT COUNT(*) FROM t"
    assert generated.raw_response.startswith("Sure.")
    assert generated.llm is not None
    assert generated.llm.model == "fake-llm"
    assert llm.calls[0][0].role == "system"
    assert "How many rows are in t?" in llm.calls[0][1].content


def test_generator_extraction_error_propagates() -> None:
    generator = LLMGenerator(FakeLLM(["I cannot answer that."]))
    with pytest.raises(SQLExtractionError):
        generator.generate(make_request())


def test_generator_via_registry_uses_injected_llm() -> None:
    llm = FakeLLM(["```sql\nSELECT 1\n```"])
    generator = default_registry().create("generator", "llm", SQLSageConfig(), llm=llm)
    assert isinstance(generator, LLMGenerator)
    assert generator.llm is llm
    assert generator.max_tokens == SQLSageConfig().llm.max_tokens


# ---------------------------------------------------------------------------
# explainer
# ---------------------------------------------------------------------------


def rows_result(rows: list[list[object]], columns: list[str], **kw: object) -> ExecutionResult:
    return ExecutionResult(columns=columns, rows=rows, row_count=len(rows), **kw)


def test_empty_result_never_reaches_llm() -> None:
    llm = FakeLLM(["There are 12 customers."])  # would be a made-up answer
    explainer = ResultExplainer(llm)
    text = explainer.explain("How many?", "SELECT 1", rows_result([], ["n"]))
    assert text == EMPTY_RESULT_EXPLANATION
    assert llm.calls == []


def test_explainer_uses_llm_and_strips_noise() -> None:
    llm = FakeLLM(["<think>hmm</think>\nGermany has 4 customers.\n"])
    text = ResultExplainer(llm).explain("q", "SELECT 1", rows_result([["Germany", 4]], ["c", "n"]))
    assert text == "Germany has 4 customers."
    assert llm.calls[0][0].content == EXPLAIN_SYSTEM


def test_explainer_falls_back_on_llm_error() -> None:
    class BrokenLLM(FakeLLM):
        def complete(self, messages: list[ChatMessage], **kw: object):  # type: ignore[override]
            raise LLMError("server down")

    text = ResultExplainer(BrokenLLM()).explain("q", "SELECT 1", rows_result([[59]], ["n"]))
    assert text == "The result is n = 59."
    assert (
        ResultExplainer(FakeLLM(["   "])).explain("q", "SELECT 1", rows_result([[59]], ["n"]))
        == "The result is n = 59."
    )


def test_template_explanations() -> None:
    assert template_explanation(rows_result([[1]], ["n"])) == "The result is n = 1."
    many = template_explanation(rows_result([[1, 2], [3, 4]], ["a", "b"], truncated=True))
    assert many == "The query returned 2 rows (a, b). The result was truncated at the row limit."
    assert "1 row (a, b)" in template_explanation(rows_result([[1, 2]], ["a", "b"]))
    assert ResultExplainer(None).explain("q", "s", rows_result([[1]], ["n"])) == (
        "The result is n = 1."
    )

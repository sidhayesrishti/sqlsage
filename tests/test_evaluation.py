"""Phase 6: dataset loaders, metrics, the evaluation runner and reports."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.errors import ConfigError, SQLSageError
from sqlsage.core.types import ChatMessage
from sqlsage.evaluation import (
    ABLATIONS,
    EvalExample,
    load_bird,
    load_custom,
    load_dataset,
    load_spider,
    query_is_ordered,
    referenced_tables,
    results_match,
    run_evaluation,
)
from sqlsage.evaluation.metrics import (
    linking_precision,
    linking_recall,
    normalize_value,
    percentile,
)
from sqlsage.evaluation.runner import check_llm, linking_ablations, load_records, select_examples
from tests.conftest import make_store_db as _make_store_db
from tests.fakes import FakeLLM

REPO = Path(__file__).resolve().parents[1]


def make_store_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return _make_store_db(path)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pred", "gold", "ordered", "expected"),
    [
        ([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], False, True),  # order ignored
        ([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], True, False),  # order required
        ([["a", 1], ["b", 2]], [[1, "a"], [2, "b"]], False, True),  # column permutation
        ([["a", 1], ["b", 2]], [[1, "a"], [2, "b"]], True, True),
        ([[1.0]], [[1]], False, True),  # 1.0 == 1
        ([[True]], [[1]], False, True),
        ([[0.1 + 0.2]], [[0.3]], False, True),  # float noise
        ([[0.31]], [[0.3]], False, False),
        ([["1"]], [[1]], False, False),  # string vs number
        ([[1], [1]], [[1]], False, False),  # multiset, not set
        ([[1], [2]], [[1], [1]], False, False),
        ([], [], False, True),
        ([[1]], [], False, False),
        ([[1, 2]], [[1]], False, False),  # different width
        ([[None, "x"]], [["x", None]], False, True),
        ([[1, 1], [2, 2]], [[1, 2], [2, 1]], False, False),  # no permutation can fix rows
    ],
)
def test_results_match(pred: list, gold: list, ordered: bool, expected: bool) -> None:
    assert results_match(pred, gold, ordered=ordered) is expected


def test_normalize_and_percentile() -> None:
    assert normalize_value(2.0) == 2
    assert isinstance(normalize_value(2.0), int)
    assert normalize_value(float("nan")) == "NaN"
    assert normalize_value(1 / 3) == 0.333333
    assert percentile([], 0.5) == 0.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([5], 0.95) == 5


@pytest.mark.parametrize(
    ("sql", "ordered"),
    [
        ("SELECT a FROM t ORDER BY a", True),
        ("SELECT a FROM t", False),
        ("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)", False),  # inner only
        ("SELECT a FROM t UNION SELECT b FROM u ORDER BY 1", True),
        ("(SELECT a FROM t ORDER BY a)", True),
        ("this is not sql ORDER BY x", True),  # unparseable: textual fallback
    ],
)
def test_query_is_ordered(sql: str, ordered: bool) -> None:
    assert query_is_ordered(sql) is ordered


def test_referenced_tables() -> None:
    sql = (
        "WITH top AS (SELECT CustomerId FROM Invoice) "
        "SELECT c.FirstName FROM customer c JOIN top ON top.CustomerId = c.CustomerId "
        "WHERE EXISTS (SELECT 1 FROM InvoiceLine)"
    )
    assert referenced_tables(sql) == {"Invoice", "customer", "InvoiceLine"}
    assert referenced_tables("garbage ((") == set()


def test_referenced_tables_resolves_schema_spelling(chinook_db: Path) -> None:
    from sqlsage.execution import SafeExecutor
    from sqlsage.schema.introspect import introspect

    with SafeExecutor(f"sqlite:///{chinook_db}") as ex:
        schema = introspect(ex)
    assert referenced_tables("SELECT * FROM track JOIN nosuch", schema=schema) == {"Track"}


def test_linking_recall() -> None:
    assert linking_recall(["A", "B"], ["a", "c"]) == 0.5
    assert linking_recall([], ["x"]) == 1.0
    assert linking_recall(["A"], []) == 0.0


def test_linking_precision() -> None:
    assert linking_precision(["A", "B"], ["a", "c", "d", "b"]) == 0.5
    assert linking_precision(["A"], []) == 0.0
    assert linking_precision([], ["x"]) == 0.0


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------


@pytest.fixture
def spider_root(tmp_path: Path) -> Path:
    root = tmp_path / "spider"
    make_store_db(root / "database" / "store" / "store.sqlite")
    data = [
        {
            "db_id": "store",
            "question": "How many customers?",
            "query": "SELECT count(*) FROM customers",
        },
        {"db_id": "store", "question": "List product names", "query": "SELECT name FROM products"},
    ]
    (root / "dev.json").write_text(json.dumps(data), encoding="utf-8")
    return root


def test_load_spider(spider_root: Path) -> None:
    examples = load_spider(spider_root)
    assert [e.id for e in examples] == ["spider-dev-0", "spider-dev-1"]
    assert examples[0].gold_sql == "SELECT count(*) FROM customers"
    assert examples[0].db_url.startswith("sqlite:///")
    assert examples[0].db_url.endswith("store/store.sqlite")
    with pytest.raises(ConfigError, match="split"):
        load_spider(spider_root, "nope")
    with pytest.raises(ConfigError, match=r"train_spider\.json"):
        load_spider(spider_root, "train")


def test_load_spider_missing_database(spider_root: Path) -> None:
    shutil.rmtree(spider_root / "database")
    with pytest.raises(ConfigError, match="not found"):
        load_spider(spider_root)


@pytest.mark.parametrize("nested", [False, True])
def test_load_bird(tmp_path: Path, nested: bool) -> None:
    base = tmp_path / "bird" / "dev" if nested else tmp_path / "bird"
    make_store_db(base / "dev_databases" / "store" / "store.sqlite")
    data = [
        {
            "question_id": 7,
            "db_id": "store",
            "question": "How many German customers?",
            "evidence": "German refers to country = 'Germany'",
            "SQL": "SELECT COUNT(*) FROM customers WHERE country = 'Germany'",
            "difficulty": "simple",
        },
        {"db_id": "store", "question": "Count orders", "evidence": "", "SQL": "SELECT 1"},
    ]
    (base / "dev.json").write_text(json.dumps(data), encoding="utf-8")
    examples = load_bird(tmp_path / "bird")
    assert examples[0].id == "bird-dev-7"
    assert examples[0].question == (
        "How many German customers? (Hint: German refers to country = 'Germany')"
    )
    assert examples[0].raw_question == "How many German customers?"
    assert examples[0].difficulty == "simple"
    assert examples[1].question == "Count orders"  # empty evidence: no hint
    plain = load_bird(tmp_path / "bird", use_evidence=False)
    assert plain[0].question == "How many German customers?"


def test_load_custom_formats(tmp_path: Path, store_db: Path) -> None:
    shared = tmp_path / "set.yaml"
    shared.write_text(
        f"db_path: {store_db.name}\nexamples:\n"
        "  - question: q1\n    sql: SELECT 1\n    difficulty: easy\n"
        "  - {id: custom, question: q2, sql: SELECT 2}\n",
        encoding="utf-8",
    )
    examples = load_custom(shared)
    assert [e.id for e in examples] == ["set-0", "custom"]
    assert examples[0].difficulty == "easy"
    assert examples[0].db_id == "set"

    listed = tmp_path / "list.json"
    listed.write_text(
        json.dumps(
            [{"question": "q", "sql": "SELECT 1", "db_url": "sqlite:///x.db", "db_id": "x"}]
        ),
        encoding="utf-8",
    )
    assert load_custom(listed)[0].db_url == "sqlite:///x.db"


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("question: not a list\n", "expected a list"),
        ("- question: q\n", "needs 'question' and 'sql'"),
        ("- question: q\n  sql: SELECT 1\n", "no db_url or db_path"),
        ("- question: q\n  sql: SELECT 1\n  db_path: missing.db\n", "not found"),
    ],
)
def test_load_custom_errors(tmp_path: Path, content: str, match: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_custom(path)


def test_bundled_chinook_eval_set(chinook_db: Path) -> None:
    examples = load_custom(REPO / "examples" / "chinook_eval.yaml")
    assert len(examples) >= 20
    assert len({e.id for e in examples}) == len(examples)
    assert {e.difficulty for e in examples} == {"easy", "medium", "hard"}
    # Every gold query is valid SQL against the Chinook schema.
    from sqlsage.execution import SafeExecutor

    with SafeExecutor(f"sqlite:///{chinook_db}") as executor:
        for example in examples:
            executor.execute(example.gold_sql)


def test_load_dataset_dispatch_and_filter(spider_root: Path) -> None:
    assert len(load_dataset("spider", spider_root)) == 2
    assert len(load_dataset("spider", spider_root, db_ids=["store"])) == 2
    with pytest.raises(ConfigError, match="No examples"):
        load_dataset("spider", spider_root, db_ids=["other"])
    with pytest.raises(ConfigError, match="Unknown dataset"):
        load_dataset("wikisql", spider_root)


def test_select_examples() -> None:
    examples = [
        EvalExample(id=str(i), question="q", gold_sql="s", db_id="d", db_url="u") for i in range(10)
    ]
    assert [e.id for e in select_examples(examples, limit=3, seed=None)] == ["0", "1", "2"]
    a = select_examples(examples, limit=5, seed=1)
    assert [e.id for e in a] == [e.id for e in select_examples(examples, limit=5, seed=1)]
    assert [e.id for e in a] != ["0", "1", "2", "3", "4"]


def test_linking_ablations() -> None:
    assert linking_ablations(ABLATIONS) == [
        "full", "full_schema", "dense", "bm25", "no_value_matching",
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# runner (mock LLM)
# ---------------------------------------------------------------------------


def oracle_llm(answers: dict[str, str]) -> FakeLLM:
    """Answers each question with a scripted SQL (looked up from the prompt)."""

    def reply(messages: Sequence[ChatMessage]) -> str:
        user = messages[-1].content
        question = re.search(r"### Question\n(.+?)(\n\n|$)", user, re.S)
        assert question is not None
        sql = answers[question.group(1).strip()]
        return f"```sql\n{sql}\n```"

    return FakeLLM(reply)


@pytest.fixture
def eval_config(tmp_path: Path) -> SQLSageConfig:
    return SQLSageConfig().with_overrides(
        {
            "index.dir": str(tmp_path / "index"),
            "embedding.provider": "hashing",
            "index.vector_backend": "numpy",
        }
    )


@pytest.fixture
def chinook_examples(chinook_db: Path) -> list[EvalExample]:
    url = f"sqlite:///{chinook_db}"

    def ex(i: int, question: str, sql: str, difficulty: str) -> EvalExample:
        return EvalExample(
            id=f"c{i}", question=question, gold_sql=sql, db_id="chinook", db_url=url,
            difficulty=difficulty,
        )  # fmt: skip

    return [
        ex(1, "How many genres are there?", "SELECT COUNT(*) FROM Genre", "easy"),
        ex(2, "List all media type names.", "SELECT Name FROM MediaType", "easy"),
        ex(
            3,
            "How many tracks per genre?",
            "SELECT g.Name, COUNT(*) FROM Track t JOIN Genre g ON g.GenreId = t.GenreId "
            "GROUP BY g.Name",
            "hard",
        ),
        ex(
            4,
            "Name the longest track.",
            "SELECT Name FROM Track ORDER BY Milliseconds DESC LIMIT 1",
            "hard",
        ),
    ]


def test_run_evaluation_end_to_end(
    eval_config: SQLSageConfig, chinook_examples: list[EvalExample], tmp_path: Path
) -> None:
    answers = {
        "How many genres are there?": "SELECT COUNT(*) FROM Genre",  # correct
        "List all media type names.": "SELECT Name FROM MediaType WHERE MediaTypeId < 3",  # wrong
        # correct, columns swapped (EX is column-order insensitive)
        "How many tracks per genre?": "SELECT COUNT(*), g.Name FROM Genre g "
        "JOIN Track t ON t.GenreId = g.GenreId GROUP BY g.Name",
        "Name the longest track.": "SELECT Nope FROM Track",  # never valid
    }
    seen: list[str] = []

    def progress(ablation: str, done: int, total: int) -> None:
        seen.append(f"{ablation}:{done}/{total}")

    report = run_evaluation(
        eval_config,
        chinook_examples,
        ablations=["full", "no_correction"],
        llm=oracle_llm(answers),
        output_dir=tmp_path / "out",
        dataset_name="chinook:test",
        progress=progress,
    )
    assert report.mode == "end-to-end"
    assert report.n_examples == 4
    full, no_corr = report.ablations
    m = full.metrics
    assert m["examples"] == 4
    assert m["scored"] == 4
    assert m["execution_accuracy"] == 0.5
    assert m["valid_sql_rate"] == 0.75
    assert m["first_attempt_valid_rate"] == 0.75
    assert m["needed_correction"] == 1
    assert m["rescue_rate"] == 0.0
    assert m["avg_attempts"] == pytest.approx((1 + 1 + 1 + 4) / 4)
    assert no_corr.metrics["avg_attempts"] == 1.0
    assert m["execution_accuracy_by_difficulty"] == {
        "easy": {"n": 2, "ex": 0.5},
        "hard": {"n": 2, "ex": 0.5},
    }
    assert {"link", "generate", "validate", "total"} <= set(m["latency_ms"])
    assert "explain" not in m["latency_ms"]  # explanations are off during evaluation
    assert seen[-1] == "no_correction:4/4"

    records = {r.id: r for r in full.records}
    assert records["c1"].exec_match is True
    assert records["c2"].exec_match is False
    assert records["c3"].exec_match is True
    assert records["c4"].exec_match is False
    assert records["c4"].error
    assert records["c3"].gold_tables == ["Genre", "Track"]

    out = Path(report.output_dir)
    assert out.parent == tmp_path / "out"
    assert out.name.startswith("chinook-test-")
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["ablations"][0]["metrics"]["execution_accuracy"] == 0.5
    assert "records" not in data["ablations"][0]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "| full | 50.0% | 75.0% |" in md
    assert "## Sample failures: full" in md
    assert "c2" in md
    assert len(load_records(out / "records-full.jsonl")) == 4


def test_gold_errors_are_not_scored(
    eval_config: SQLSageConfig, chinook_examples: list[EvalExample], tmp_path: Path
) -> None:
    broken = chinook_examples[0].model_copy(update={"gold_sql": "SELECT nope FROM Genre"})
    report = run_evaluation(
        eval_config,
        [broken],
        llm=oracle_llm({"How many genres are there?": "SELECT COUNT(*) FROM Genre"}),
        output_dir=tmp_path,
    )
    m = report.ablations[0].metrics
    assert m["gold_errors"] == 1
    assert m["scored"] == 0
    assert m["execution_accuracy"] is None
    assert report.ablations[0].records[0].gold_error


def test_linking_only_evaluation(
    eval_config: SQLSageConfig, chinook_examples: list[EvalExample], tmp_path: Path
) -> None:
    report = run_evaluation(
        eval_config,
        chinook_examples,
        ablations=list(ABLATIONS),
        linking_only=True,
        output_dir=tmp_path,
    )
    assert report.mode == "linking"
    assert report.llm_model is None
    assert report.skipped_ablations == ["no_correction", "no_few_shot"]
    names = [a.name for a in report.ablations]
    assert names == ["full", "full_schema", "dense", "bm25", "no_value_matching"]
    full_schema = next(a for a in report.ablations if a.name == "full_schema")
    assert full_schema.metrics["linking_recall"] == 1.0
    assert full_schema.metrics["avg_linked_tables"] == 11
    # Showing all 11 tables is maximally recall-safe and minimally precise.
    full = next(a for a in report.ablations if a.name == "full")
    assert full.metrics["linking_precision"] > full_schema.metrics["linking_precision"]
    assert "execution_accuracy" not in full_schema.metrics
    md = (Path(report.output_dir) / "report.md").read_text(encoding="utf-8")
    assert "| full_schema | 100.0% | 100.0% |" in md
    assert "Skipped (no effect on linking): no_correction, no_few_shot" in md


def test_run_evaluation_argument_errors(
    eval_config: SQLSageConfig, chinook_examples: list[EvalExample], tmp_path: Path
) -> None:
    with pytest.raises(ConfigError, match="Unknown ablation"):
        run_evaluation(eval_config, chinook_examples, ablations=["magic"], output_dir=tmp_path)
    with pytest.raises(ConfigError, match="No examples"):
        run_evaluation(eval_config, [], output_dir=tmp_path)
    with pytest.raises(ConfigError, match="change schema linking"):
        run_evaluation(
            eval_config, chinook_examples, ablations=["no_correction"], linking_only=True,
            output_dir=tmp_path,
        )  # fmt: skip


def test_check_llm_fails_fast() -> None:
    from sqlsage.core.errors import LLMError

    class Down(FakeLLM):
        def complete(self, messages, **kw):  # type: ignore[no-untyped-def, override]
            raise LLMError("connection refused")

    with pytest.raises(SQLSageError, match="--linking-only"):
        check_llm(Down())
    check_llm(FakeLLM(["OK"]))  # reachable: no error

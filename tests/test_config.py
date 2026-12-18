from __future__ import annotations

from pathlib import Path

import pytest

from sqlsage.core.config import SQLSageConfig, env_overrides, load_config
from sqlsage.core.errors import ConfigError

pytestmark = pytest.mark.usefixtures("clean_env")


def test_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no ./config.yaml here
    cfg = load_config(env={})
    assert cfg.llm.provider == "ollama"
    assert cfg.llm.model == "qwen2.5-coder:7b"
    assert cfg.execution.row_limit == 1000
    assert cfg.correction.max_retries == 3
    assert cfg.retrieval.strategy == "hybrid"
    assert cfg.components.executor == "safe"


def test_yaml_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  model: llama3.1:8b\n  temperature: 0.2\n"
        "execution:\n  row_limit: 50\n"
        "logging:\n  json: true\n",
        encoding="utf-8",
    )
    cfg = load_config(path, env={})
    assert cfg.llm.model == "llama3.1:8b"
    assert cfg.llm.temperature == 0.2
    assert cfg.execution.row_limit == 50
    assert cfg.logging.json_output is True
    # untouched sections keep defaults
    assert cfg.llm.base_url == "http://localhost:11434"


def test_env_overrides_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("execution:\n  row_limit: 50\n", encoding="utf-8")
    env = {
        "SQLSAGE_EXECUTION_ROW_LIMIT": "25",
        "SQLSAGE_LLM_MODEL": "sqlcoder:7b",
        "SQLSAGE_VALIDATION_EXPLAIN": "false",
        "SQLSAGE_INDEX_PII_PATTERNS": "[email, ssn]",
        "SQLSAGE_LLM_API_KEY": "12345",
        "SQLSAGE_LOGGING_JSON": "true",
    }
    cfg = load_config(path, env=env)
    assert cfg.execution.row_limit == 25
    assert cfg.llm.model == "sqlcoder:7b"
    assert cfg.validation.explain is False
    assert cfg.index.pii_patterns == ["email", "ssn"]
    assert cfg.llm.api_key == "12345"
    assert cfg.logging.json_output is True


def test_env_var_pointing_at_config_file(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text("llm:\n  provider: openai_compatible\n", encoding="utf-8")
    cfg = load_config(env={"SQLSAGE_CONFIG": str(path)})
    assert cfg.llm.provider == "openai_compatible"


def test_unrelated_sqlsage_env_vars_ignored() -> None:
    assert env_overrides({"SQLSAGE_TEST_PG_URL": "x", "SQLSAGE_CONFIG": "y", "PATH": "z"}) == {}


def test_env_null_value() -> None:
    cfg = load_config(env={"SQLSAGE_LLM_API_KEY": "null"})
    assert cfg.llm.api_key is None


def test_explicit_overrides_win() -> None:
    cfg = load_config(
        env={"SQLSAGE_EXECUTION_ROW_LIMIT": "25"},
        overrides={"execution.row_limit": 5, "retrieval.strategy": "bm25"},
    )
    assert cfg.execution.row_limit == 5
    assert cfg.retrieval.strategy == "bm25"


def test_with_overrides_returns_copy() -> None:
    base = SQLSageConfig()
    changed = base.with_overrides({"correction.enabled": False})
    assert changed.correction.enabled is False
    assert base.correction.enabled is True


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("llm:\n  modle: x\n", r"llm\.modle"),
        ("execution:\n  row_limit: -1\n", r"row_limit"),
        ("retrieval:\n  strategy: magic\n", r"strategy"),
        ("not_a_section: {}\n", r"not_a_section"),
        ("- just\n- a list\n", r"mapping"),
        ("llm: [unclosed\n", r"Could not read"),
    ],
)
def test_invalid_yaml_reported(tmp_path: Path, content: str, match: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_config(path, env={})


def test_env_typo_in_known_section_is_an_error() -> None:
    with pytest.raises(ConfigError, match=r"execution\.row_limt"):
        load_config(env={"SQLSAGE_EXECUTION_ROW_LIMT": "5"})


def test_bad_env_value_reported() -> None:
    with pytest.raises(ConfigError, match="row_limit"):
        load_config(env={"SQLSAGE_EXECUTION_ROW_LIMIT": "lots"})


def test_missing_explicit_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config("definitely/missing.yaml", env={})


def test_bad_override_key() -> None:
    with pytest.raises(ConfigError, match=r"section\.key"):
        SQLSageConfig().with_overrides({"row_limit": 5})
    with pytest.raises(ConfigError, match="Unknown config section"):
        SQLSageConfig().with_overrides({"nope.row_limit": 5})


def test_shipped_example_config_is_valid() -> None:
    example = Path(__file__).resolve().parents[1] / "config.yaml"
    if not example.exists():
        pytest.skip("no config.yaml at repo root")
    load_config(example, env={})

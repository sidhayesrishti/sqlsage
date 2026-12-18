"""Configuration: typed defaults, a YAML file, and environment overrides.

Precedence (lowest -> highest):

1. defaults declared on the models below;
2. a YAML file (``--config``, ``$SQLSAGE_CONFIG``, or ``./config.yaml`` if present);
3. environment variables ``SQLSAGE_<SECTION>_<KEY>`` (e.g. ``SQLSAGE_LLM_MODEL``,
   ``SQLSAGE_EXECUTION_ROW_LIMIT``);
4. explicit overrides passed by the caller (CLI flags, ablation runs).

Every model forbids unknown keys so a typo in ``config.yaml`` or an env var is an
error instead of a silently ignored setting.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from sqlsage.core.errors import ConfigError

ENV_PREFIX = "SQLSAGE_"
CONFIG_ENV_VAR = "SQLSAGE_CONFIG"
DEFAULT_CONFIG_FILE = "config.yaml"
#: Strategy name meaning "no retrieval: give the generator the whole schema".
FULL_SCHEMA_STRATEGY = "full"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class DatabaseConfig(_Section):
    #: Default database URL, used when a command does not pass one explicitly.
    url: str | None = None
    #: Schema to introspect (Postgres); ``None`` = the connection's default schema.
    db_schema: str | None = None


class LLMConfig(_Section):
    #: Registered LLM component: ``ollama``, ``openai_compatible`` (or a plugin).
    provider: str = "ollama"
    #: Code-capable default that runs comfortably on a laptop GPU / Apple silicon.
    model: str = "qwen2.5-coder:7b"
    base_url: str = "http://localhost:11434"
    api_key: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    #: Ollama context window; the default 2048 is too small for schema prompts.
    num_ctx: int = Field(default=8192, gt=0)
    timeout_s: float = Field(default=120.0, gt=0)


class EmbeddingConfig(_Section):
    #: ``sentence_transformers`` (needs the ``[ml]`` extra) or ``hashing`` (no model).
    provider: str = "sentence_transformers"
    model: str = "BAAI/bge-small-en-v1.5"
    device: str = "cpu"
    batch_size: int = Field(default=64, gt=0)


class IndexConfig(_Section):
    #: Root directory for per-database index artefacts.
    dir: str = ".sqlsage"
    samples_per_column: int = Field(default=5, ge=0)
    #: Columns with more distinct values than this are not sampled (IDs, names, free text).
    max_sample_cardinality: int = Field(default=200, ge=1)
    #: Case-insensitive regexes over column names; matches are never sampled.
    pii_patterns: list[str] = Field(
        default_factory=lambda: [
            r"e_?mail",
            r"phone",
            r"fax",
            r"ssn|social_?security",
            r"passw(or)?d|secret|token|api_?key|salt|hash",
            r"credit_?card|card_?num|iban|account_?num",
            r"birth|\bdob\b",
            r"address|street",
            r"(^|_)ip(_?addr(ess)?)?$",
        ]
    )
    #: Ask the LLM for one-line table/column descriptions at index time (cached).
    describe_with_llm: bool = False
    #: Max characters of a sampled value (long text is useless for linking).
    max_value_length: int = Field(default=60, ge=1)
    #: Vector store backend: ``chroma`` (needs ``[ml]``) or ``numpy`` (in-process).
    vector_backend: Literal["chroma", "numpy"] = "chroma"
    include_views: bool = True
    #: Count rows per table (bounded by the execution timeout).
    count_rows: bool = True
    #: Add FK graph edges inferred from naming (``orders.customer_id`` ->
    #: ``customers.customer_id``) when a table pair has no declared FK.
    infer_foreign_keys: bool = True


class RetrievalConfig(_Section):
    #: ``hybrid`` | ``dense`` | ``bm25`` | ``full`` (no retrieval, whole schema), or the
    #: name of a retriever registered by a plugin.
    strategy: str = "hybrid"
    #: Candidates pulled from each retriever before fusion.
    top_k: int = Field(default=40, gt=0)
    #: Tables kept after ranking (before join-path completion).
    max_tables: int = Field(default=5, gt=0)
    #: Reciprocal Rank Fusion constant (60 is the value from Cormack et al., 2009).
    rrf_k: int = Field(default=60, gt=0)
    value_matching: bool = True
    #: Weight of a value hit, expressed as an extra RRF list contribution.
    value_boost: float = Field(default=2.0, ge=0.0)
    join_path_completion: bool = True
    #: Longest FK path (in hops) that join-path completion will bridge.
    max_join_hops: int = Field(default=3, ge=1)
    #: Approximate token budget for the rendered schema subset.
    token_budget: int = Field(default=2500, gt=0)

    @field_validator("strategy")
    @classmethod
    def _known_strategy(cls, value: str) -> str:
        if value == FULL_SCHEMA_STRATEGY:
            return value
        from sqlsage.core.registry import default_registry  # lazy: registry is heavier

        available = default_registry().names("retriever")
        if value not in available:
            choices = ", ".join([FULL_SCHEMA_STRATEGY, *available])
            raise ValueError(f"unknown retrieval strategy {value!r} (choose from: {choices})")
        return value


class GenerationConfig(_Section):
    few_shot: bool = True
    few_shot_k: int = Field(default=3, ge=0)
    #: Path to a JSON/YAML example bank; ``None`` uses the built-in bank.
    examples_path: str | None = None
    #: Add a short natural-language explanation of the result (one extra LLM call).
    explain_results: bool = True


class ValidationConfig(_Section):
    check_schema: bool = True
    explain: bool = True


class CorrectionConfig(_Section):
    enabled: bool = True
    max_retries: int = Field(default=3, ge=0)
    widen_on_unknown: bool = True


class ExecutionConfig(_Section):
    row_limit: int = Field(default=1000, gt=0)
    timeout_s: float = Field(default=30.0, gt=0)


class MemoryConfig(_Section):
    enabled: bool = True
    max_turns: int = Field(default=5, ge=1)


class ComponentsConfig(_Section):
    """Registry names of the pluggable components.

    The LLM and embedder are chosen by ``llm.provider`` / ``embedding.provider``, and the
    retriever by ``retrieval.strategy`` (so retrieval ablations flip a single key).
    """

    indexer: str = "default"
    linker: str = "default"
    generator: str = "llm"
    validator: str = "default"
    executor: str = "safe"


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_output: bool = Field(default=False, alias="json")

    model_config = ConfigDict(extra="forbid", validate_assignment=True, populate_by_name=True)


class ServerConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, lt=65536)
    max_sessions: int = Field(default=1000, gt=0)
    #: Let API requests pick any ``db_url``. Set to false when the API is exposed to
    #: untrusted clients: SQLite URLs could otherwise read any database file on the host.
    allow_request_db_url: bool = True


class SQLSageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    correction: CorrectionConfig = Field(default_factory=CorrectionConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    components: ComponentsConfig = Field(default_factory=ComponentsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def with_overrides(self, overrides: Mapping[str, Any]) -> SQLSageConfig:
        """Return a copy with dotted-key overrides applied, e.g. ``{"llm.model": "x"}``."""
        data = self.model_dump(by_alias=True)
        for dotted, value in overrides.items():
            _set_dotted(data, dotted, value)
        return _validate(data, source="overrides")


SECTIONS: tuple[str, ...] = tuple(SQLSageConfig.model_fields)


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    section, _, key = dotted.partition(".")
    if not key:
        raise ConfigError(f"Override key {dotted!r} must look like 'section.key'")
    if section not in SECTIONS:
        raise ConfigError(f"Unknown config section {section!r} in override {dotted!r}")
    data.setdefault(section, {})[key] = value


def _deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _validate(data: Mapping[str, Any], *, source: str) -> SQLSageConfig:
    try:
        return SQLSageConfig.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"Invalid configuration ({source}): {problems}") from exc


def _env_value(raw: str) -> Any:
    """Env values are strings; pydantic coerces scalars. Lists/maps use YAML syntax."""
    stripped = raw.strip()
    if stripped.startswith(("[", "{")):
        try:
            return yaml.safe_load(stripped)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Could not parse structured env value {raw!r}: {exc}") from exc
    if stripped.lower() in {"null", "none", "~"}:
        return None
    return raw


def env_overrides(env: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Extract ``SQLSAGE_<SECTION>_<KEY>`` variables into a nested dict.

    Variables whose section is not a config section (``SQLSAGE_CONFIG``,
    ``SQLSAGE_TEST_PG_URL`` ...) are ignored; an unknown *key* inside a known
    section is reported by validation, since it is almost certainly a typo.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, raw in env.items():
        upper = name.upper()
        if not upper.startswith(ENV_PREFIX) or upper == CONFIG_ENV_VAR:
            continue
        rest = upper[len(ENV_PREFIX) :].lower()
        section, _, key = rest.partition("_")
        if section in SECTIONS and key:
            out.setdefault(section, {})[key] = _env_value(raw)
    return out


def resolve_config_path(path: str | os.PathLike[str] | None, env: Mapping[str, str]) -> Path | None:
    if path is not None:
        resolved = Path(path)
        if not resolved.is_file():
            raise ConfigError(f"Config file not found: {resolved}")
        return resolved
    if env.get(CONFIG_ENV_VAR):
        resolved = Path(env[CONFIG_ENV_VAR])
        if not resolved.is_file():
            raise ConfigError(f"${CONFIG_ENV_VAR} points at a missing file: {resolved}")
        return resolved
    default = Path(DEFAULT_CONFIG_FILE)
    return default if default.is_file() else None


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> SQLSageConfig:
    env = os.environ if env is None else env
    data: dict[str, Any] = {}

    config_path = resolve_config_path(path, env)
    if config_path is not None:
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"Could not read config file {config_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"Config file {config_path} must contain a mapping at top level")
        data = _deep_merge(data, loaded)

    data = _deep_merge(data, env_overrides(env))
    config = _validate(data, source=str(config_path) if config_path else "environment")
    if overrides:
        config = config.with_overrides(overrides)
    return config

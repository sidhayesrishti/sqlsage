"""Pydantic data model shared by every component.

All data crossing a component boundary is one of these models, which keeps the
plugin contracts explicit and makes results trivially JSON-serialisable for the
API and the evaluation reports.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ForeignKey(_Model):
    """A (possibly composite) foreign key from ``columns`` to ``ref_table.ref_columns``."""

    columns: list[str]
    ref_table: str
    ref_columns: list[str]


class ColumnInfo(_Model):
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False
    #: Most frequent values, shown to the LLM in the schema prompt.
    sample_values: list[str] = Field(default_factory=list)
    #: Complete distinct value set for low-cardinality columns (empty otherwise).
    #: Not shown in prompts; feeds BM25 and value matching.
    known_values: list[str] = Field(default_factory=list)
    #: Why the column was not sampled ("pii", "high_cardinality", "binary", ...).
    sampling_skipped: str | None = None
    description: str | None = None


class TableInfo(_Model):
    name: str
    columns: list[ColumnInfo]
    primary_key: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    is_view: bool = False
    description: str | None = None
    row_count: int | None = None

    def column(self, name: str) -> ColumnInfo | None:
        lowered = name.lower()
        return next((c for c in self.columns if c.name.lower() == lowered), None)


class SchemaInfo(_Model):
    """A full introspected database schema."""

    dialect: str
    tables: list[TableInfo]

    def table(self, name: str) -> TableInfo | None:
        lowered = name.lower()
        return next((t for t in self.tables if t.name.lower() == lowered), None)

    def structure_hash(self) -> str:
        """Content hash of the *structure* (tables, columns, types, keys).

        Sample values, descriptions and row counts are deliberately excluded:
        they change with the data, and re-indexing on every insert would defeat
        the purpose of caching. Ordering is normalised so the hash is stable
        across introspection runs.
        """
        payload = {
            "dialect": self.dialect,
            "tables": sorted(
                (
                    {
                        "name": t.name.lower(),
                        "view": t.is_view,
                        "columns": sorted(
                            (c.name.lower(), c.type.upper(), c.nullable, c.primary_key)
                            for c in t.columns
                        ),
                        "pk": sorted(c.lower() for c in t.primary_key),
                        "fks": sorted(
                            (
                                tuple(c.lower() for c in fk.columns),
                                fk.ref_table.lower(),
                                tuple(c.lower() for c in fk.ref_columns),
                            )
                            for fk in t.foreign_keys
                        ),
                    }
                    for t in self.tables
                ),
                key=lambda d: d["name"],
            ),
        }
        blob = json.dumps(payload, sort_keys=True, default=list).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Retrieval / schema linking
# ---------------------------------------------------------------------------


class DocKind(str, Enum):
    TABLE = "table"
    COLUMN = "column"


class SchemaDocument(_Model):
    """A retrievable unit: one table or one column, rendered as text."""

    id: str  # "table:<t>" or "column:<t>.<c>"
    kind: DocKind
    table: str
    column: str | None = None
    text: str
    values: list[str] = Field(default_factory=list)

    @staticmethod
    def table_id(table: str) -> str:
        return f"table:{table}"

    @staticmethod
    def column_id(table: str, column: str) -> str:
        return f"column:{table}.{column}"


class ScoredDocument(_Model):
    doc: SchemaDocument
    score: float
    source: str  # "dense", "bm25", "value", "rrf", ...


class ValueMatch(_Model):
    """A database value mentioned in the question ("Germany" -> Customer.Country)."""

    table: str
    column: str
    #: The value exactly as stored in the database (use this spelling in SQL).
    value: str
    #: The question text that matched it.
    matched_text: str
    score: float
    exact: bool = True

    @property
    def column_ref(self) -> str:
        return f"{self.table}.{self.column}"


class SchemaSubset(_Model):
    """The slice of the schema handed to the SQL generator.

    ``tables`` holds the tables *as shown* to the model (columns pruned for the
    token budget are absent); validation always runs against the full schema.
    """

    tables: list[TableInfo]
    ddl: str
    token_estimate: int
    # Bookkeeping for evaluation, widening and debugging.
    linked_columns: list[str] = Field(default_factory=list)  # "table.column"
    bridge_tables: list[str] = Field(default_factory=list)
    value_matches: list[ValueMatch] = Field(default_factory=list)
    #: Relevance score per selected (non-bridge) table, best first.
    table_scores: dict[str, float] = Field(default_factory=dict)
    #: Tables in the subset with at least one column left out to fit the budget.
    pruned_tables: list[str] = Field(default_factory=list)
    is_full_schema: bool = False

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]


# ---------------------------------------------------------------------------
# LLM / generation
# ---------------------------------------------------------------------------


class ChatMessage(_Model):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(_Model):
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0


class FewShotExample(_Model):
    question: str
    sql: str
    db_id: str | None = None
    #: Only shown for this dialect (``None`` = dialect-neutral SQL).
    dialect: str | None = None


class ConversationTurn(_Model):
    question: str
    standalone_question: str
    sql: str | None = None


class CorrectionFeedback(_Model):
    """What the generator is told when a previous attempt failed."""

    failed_sql: str
    error: str
    stage: str


class GenerationRequest(_Model):
    question: str
    dialect: str
    schema_subset: SchemaSubset
    examples: list[FewShotExample] = Field(default_factory=list)
    history: list[ConversationTurn] = Field(default_factory=list)
    feedback: list[CorrectionFeedback] = Field(default_factory=list)


class GeneratedSQL(_Model):
    sql: str
    raw_response: str
    llm: LLMResponse | None = None


# ---------------------------------------------------------------------------
# Validation / execution
# ---------------------------------------------------------------------------


class IssueKind(str, Enum):
    PARSE = "parse"
    UNSAFE = "unsafe"
    UNKNOWN_TABLE = "unknown_table"
    UNKNOWN_COLUMN = "unknown_column"
    AMBIGUOUS_COLUMN = "ambiguous_column"
    EXPLAIN = "explain"
    EXECUTION = "execution"
    TIMEOUT = "timeout"
    EMPTY = "empty"


class ValidationIssue(_Model):
    kind: IssueKind
    message: str
    identifier: str | None = None  # offending table / column name, if any


class ValidationResult(_Model):
    ok: bool
    sql: str  # normalised / transpiled SQL (or the input if parsing failed)
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def error_message(self) -> str:
        return "; ".join(i.message for i in self.issues)


class ExecutionResult(_Model):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# End-to-end results
# ---------------------------------------------------------------------------


class Attempt(_Model):
    """One generate -> validate -> execute round of the correction loop."""

    number: int
    sql: str
    ok: bool
    stage: str  # "generate" | "validate" | "execute" | "done"
    error: str | None = None
    widened_schema: bool = False
    elapsed_ms: float = 0.0


class QueryResult(_Model):
    question: str
    standalone_question: str
    success: bool
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    empty: bool = False
    explanation: str | None = None
    error: str | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    #: Tables schema linking selected for the question (before any widening).
    schema_tables: list[str] = Field(default_factory=list)
    #: Estimated prompt tokens of that schema subset.
    schema_tokens: int = 0
    #: Tables added by schema widening during self-correction.
    widened_tables: list[str] = Field(default_factory=list)
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def correction_attempts(self) -> int:
        """Retries after the first attempt (0 means first try succeeded)."""
        return max(0, len(self.attempts) - 1)


class IndexStatus(_Model):
    db_url: str  # password masked
    index_dir: str
    indexed: bool
    schema_hash: str | None = None
    current_hash: str | None = None
    #: True when the schema or index-affecting settings changed since indexing.
    stale: bool = False
    stale_reason: str | None = None
    #: True if the last ``index()`` call reused an up-to-date index.
    reused: bool = False
    tables: int = 0
    columns: int = 0
    documents: int = 0
    sampled_columns: int = 0
    embedding_model: str | None = None
    indexed_at: str | None = None
    elapsed_ms: float = 0.0

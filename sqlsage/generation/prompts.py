"""Prompt construction for SQL generation and result explanation.

One system message holds the rules; one user message holds the schema,
examples, conversation and question, in that order. A single user turn suits
small local models better than a synthetic multi-turn exchange. Correction
feedback is appended as a "previous attempts" section with the failed SQL and
the exact error, followed by an explicit instruction to fix it.

Prompts are plain strings in this module (no template engine), so they are
easy to read and test, and every part has a reason:

* the dialect is named, with the handful of functions models most often get
  wrong in it (date parts, string concatenation, case-insensitive match);
* the ``question value:`` convention from the schema renderer is explained,
  because using the stored spelling of a value fixes many silent wrong answers;
* "no LIMIT unless asked" stops models from truncating answers. The executor
  already enforces a row cap.
"""

from __future__ import annotations

from sqlsage.core.types import ChatMessage, ExecutionResult, GenerationRequest

DIALECT_NAMES = {"sqlite": "SQLite", "postgres": "PostgreSQL"}

DIALECT_TIPS = {
    "sqlite": (
        "SQLite specifics: extract date parts with strftime('%Y', col) / strftime('%m', col); "
        "concatenate strings with ||; there is no ILIKE (LIKE is already case-insensitive "
        "for ASCII); integer division truncates, so multiply by 1.0 for ratios."
    ),
    "postgres": (
        "PostgreSQL specifics: extract date parts with EXTRACT(YEAR FROM col) or date_trunc; "
        "use ILIKE for case-insensitive matching; identifiers containing upper-case letters "
        'must be double-quoted exactly as in the schema (e.g. "CustomerId"); integer division '
        "truncates, so cast to numeric for ratios."
    ),
}

SYSTEM_TEMPLATE = """You are an expert {dialect_name} data analyst. Write one read-only SQL query \
that answers the user's question using the database schema provided.

Rules:
- Reply with exactly one SELECT query (WITH ... SELECT is fine) in a ```sql code block.
- Use only the tables and columns shown in the schema. Never invent names.
- Join tables through the REFERENCES (foreign key) relationships shown.
- Comments after a column show example values. "question value: 'X'" marks the exact \
stored spelling of a value mentioned in the question: use it verbatim in filters.
- Use single quotes for string literals.
- Select only the columns needed to answer the question; avoid SELECT * unless whole rows \
are asked for.
- Do not add LIMIT unless the question asks for a specific number of results \
(top N, the highest, the first ...).
- {dialect_tips}"""

FIX_INSTRUCTION = (
    "Write a corrected query that fixes the errors above. Use only names that appear in the "
    "schema. Reply with the corrected query in a ```sql code block."
)


def system_prompt(dialect: str) -> str:
    return SYSTEM_TEMPLATE.format(
        dialect_name=DIALECT_NAMES.get(dialect, dialect),
        dialect_tips=DIALECT_TIPS.get(dialect, f"Write SQL for the {dialect} dialect."),
    )


def _fenced(sql: str) -> str:
    return f"```sql\n{sql.strip()}\n```"


def user_prompt(request: GenerationRequest) -> str:
    parts = [f"### Database schema ({DIALECT_NAMES.get(request.dialect, request.dialect)})"]
    parts.append(_fenced(request.schema_subset.ddl))

    if request.examples:
        parts.append(
            "### Examples of similar questions (follow the pattern; their tables may differ "
            "from this schema)"
        )
        for example in request.examples:
            parts.append(f"Question: {example.question}\n{_fenced(example.sql)}")

    if request.history:
        parts.append(
            "### Conversation so far (the new question may refer to these earlier questions)"
        )
        for turn in request.history:
            entry = f"Question: {turn.standalone_question}"
            if turn.sql:
                entry += "\n" + _fenced(turn.sql)
            parts.append(entry)

    parts.append(f"### Question\n{request.question}")

    if request.feedback:
        parts.append("### Previous attempts that failed")
        for i, fb in enumerate(request.feedback, 1):
            attempt = f"Attempt {i} ({fb.stage} error):"
            if fb.failed_sql:
                attempt += "\n" + _fenced(fb.failed_sql)
            attempt += f"\nError: {fb.error}"
            parts.append(attempt)
        parts.append(FIX_INSTRUCTION)

    return "\n\n".join(parts)


def generation_messages(request: GenerationRequest) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=system_prompt(request.dialect)),
        ChatMessage(role="user", content=user_prompt(request)),
    ]


# -- result explanation ------------------------------------------------------------

EXPLAIN_SYSTEM = (
    "You explain database query results to a non-technical user in 1-3 short sentences. "
    "State the answer to the question using only the data shown. Do not speculate, do not "
    "add information that is not in the rows, and do not describe the SQL in detail."
)


def _cell(value: object, width: int = 60) -> str:
    text = "NULL" if value is None else str(value)
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def result_table(result: ExecutionResult, max_rows: int) -> str:
    header = "| " + " | ".join(result.columns) + " |"
    rule = "|" + "|".join("---" for _ in result.columns) + "|"
    rows = ["| " + " | ".join(_cell(v) for v in row) + " |" for row in result.rows[:max_rows]]
    return "\n".join([header, rule, *rows])


def explanation_messages(
    question: str, sql: str, result: ExecutionResult, *, max_rows: int = 20
) -> list[ChatMessage]:
    shown = min(len(result.rows), max_rows)
    notes: list[str] = []
    if result.row_count > shown or result.truncated:
        notes.append(
            f"Only the first {shown} rows are shown"
            + (" and the result was truncated by the row limit" if result.truncated else "")
            + "; say so if it matters for the answer."
        )
    content = "\n\n".join(
        [
            f"Question: {question}",
            f"SQL:\n{_fenced(sql)}",
            f"Result ({result.row_count} row{'s' if result.row_count != 1 else ''}):\n"
            + result_table(result, max_rows),
            *notes,
            "Answer the question in plain English based only on this result.",
        ]
    )
    return [
        ChatMessage(role="system", content=EXPLAIN_SYSTEM),
        ChatMessage(role="user", content=content),
    ]

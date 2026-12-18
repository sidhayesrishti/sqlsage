"""Rich rendering for the CLI (kept apart from command wiring so it stays testable)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from sqlsage.core.types import IndexStatus, QueryResult, SchemaInfo, TableInfo

MAX_CELL = 60


def _cell(value: Any) -> Text:
    if value is None:
        return Text("NULL", style="dim italic")
    text = str(value)
    if len(text) > MAX_CELL:
        text = text[: MAX_CELL - 1] + "…"
    return Text(text)


def sql_panel(sql: str, title: str = "SQL") -> Panel:
    return Panel(
        Syntax(sql, "sql", word_wrap=True, background_color="default", theme="ansi_dark"),
        title=title,
        title_align="left",
        border_style="blue",
    )


def rows_table(columns: Sequence[str], rows: Sequence[Sequence[Any]], max_rows: int) -> Table:
    table = Table(show_lines=False, header_style="bold", row_styles=["", "dim"])
    for column in columns:
        table.add_column(column, overflow="fold")
    for row in rows[:max_rows]:
        table.add_row(*(_cell(v) for v in row))
    return table


def attempts_table(result: QueryResult) -> Table:
    table = Table(title="Attempts", title_justify="left", header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("stage")
    table.add_column("ok")
    table.add_column("widened")
    table.add_column("error", overflow="fold")
    for a in result.attempts:
        table.add_row(
            str(a.number),
            a.stage,
            "[green]yes[/]" if a.ok else "[red]no[/]",
            "yes" if a.widened_schema else "",
            a.error or "",
        )
    return table


def footer(result: QueryResult) -> Text:
    parts = [f"{len(result.attempts)} attempt{'s' if len(result.attempts) != 1 else ''}"]
    if result.correction_attempts:
        parts[0] += f" ({result.correction_attempts} self-correction"
        parts[0] += "s)" if result.correction_attempts > 1 else ")"
    if result.schema_tables:
        parts.append("tables: " + ", ".join(result.schema_tables))
    if result.widened_tables:
        parts.append("widened: +" + ", +".join(result.widened_tables))
    total = result.stage_latency_ms.get("total")
    if total is not None:
        parts.append(f"{total / 1000:.2f}s")
    return Text(" · ".join(parts), style="dim")


def render_result(
    console: Console,
    result: QueryResult,
    *,
    show_sql: bool = True,
    max_rows: int = 20,
    show_attempts: bool = False,
) -> None:
    if result.standalone_question != result.question:
        console.print(Text(f"Interpreted as: {result.standalone_question}", style="italic dim"))

    if not result.success:
        body: list[Any] = [Text(result.error or "Query failed.", style="red")]
        if result.sql:
            body.append(sql_panel(result.sql, "Last SQL tried"))
        console.print(
            Panel(Group(*body), title="No answer", border_style="red", title_align="left")
        )
        console.print(attempts_table(result))
        return

    if show_sql and result.sql:
        title = (
            "SQL"
            if not result.correction_attempts
            else f"SQL (after {len(result.attempts)} attempts)"
        )
        console.print(sql_panel(result.sql, title))
    if show_attempts and result.correction_attempts:
        console.print(attempts_table(result))

    if result.empty:
        console.print(
            Panel(
                "The query returned no rows: the database has no data matching this question.",
                border_style="yellow",
                title="Empty result",
                title_align="left",
            )
        )
    else:
        console.print(rows_table(result.columns, result.rows, max_rows))
        notes = []
        if result.row_count > max_rows:
            notes.append(f"showing {max_rows} of {result.row_count} rows")
        if result.truncated:
            notes.append("result truncated at the configured row limit")
        if notes:
            console.print(Text("(" + "; ".join(notes) + ")", style="dim"))
        if result.explanation:
            console.print(Text.assemble(("Answer: ", "bold green"), result.explanation))
    console.print(footer(result))


def status_table(statuses: Sequence[IndexStatus]) -> Table:
    table = Table(title="Indexed databases", title_justify="left", header_style="bold")
    for column in ("database", "state", "tables", "columns", "docs", "embedding", "indexed at"):
        table.add_column(column, overflow="fold")
    for s in statuses:
        if not s.indexed:
            state = "[red]not indexed[/]"
        elif s.stale:
            state = f"[yellow]stale ({s.stale_reason})[/]"
        elif s.current_hash is None:
            state = "indexed"
        else:
            state = "[green]up to date[/]"
        table.add_row(
            s.db_url,
            state,
            str(s.tables or ""),
            str(s.columns or ""),
            str(s.documents or ""),
            s.embedding_model or "",
            s.indexed_at or "",
        )
    return table


def schema_overview(schema: SchemaInfo) -> Table:
    table = Table(title="Schema", title_justify="left", header_style="bold")
    table.add_column("table")
    table.add_column("rows", justify="right")
    table.add_column("columns", overflow="fold")
    for t in schema.tables:
        table.add_row(
            t.name + (" (view)" if t.is_view else ""),
            "" if t.row_count is None else str(t.row_count),
            ", ".join(c.name for c in t.columns),
        )
    return table


def table_ddl(table: TableInfo, dialect: str) -> Panel:
    from sqlsage.linking.render import SchemaRenderer

    ddl = SchemaRenderer(dialect=dialect).render([table]).ddl
    return sql_panel(ddl, table.name)

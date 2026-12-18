"""Command-line interface (Click + Rich).

::

    sqlsage index  <db_url> [--force]
    sqlsage query  <db_url> "<question>" [--json] [--strategy hybrid|dense|bm25|full] ...
    sqlsage chat   <db_url>              (/quit /clear /schema [table] /sql /history /help)
    sqlsage status [db_url]
    sqlsage eval   --dataset spider|bird|custom --path PATH [--ablation ...] [--linking-only]
    sqlsage serve  [--host] [--port]

Global options: ``--config PATH``, ``-v``/``-vv`` (log level), ``--json-logs``.
Errors derived from :class:`SQLSageError` print a one-line message and exit with
status 1. ``-vv`` also shows the traceback.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import click
from rich.console import Console

from sqlsage import __version__
from sqlsage.core.config import SQLSageConfig, load_config
from sqlsage.core.errors import SQLSageError
from sqlsage.core.logging import configure_logging

F = TypeVar("F", bound=Callable[..., Any])

console = Console()
err_console = Console(stderr=True)


@dataclass
class CliState:
    config_path: str | None
    verbose: int

    def config(self, overrides: dict[str, Any] | None = None) -> SQLSageConfig:
        return load_config(self.config_path, overrides=overrides or None)


def _quiet_third_party(verbose: int) -> None:
    """Silence model-download progress bars and library chatter unless -vv."""
    if verbose >= 2:
        return
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    # huggingface_hub resets its logger level from this variable on import.
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("huggingface_hub", "sentence_transformers", "transformers", "chromadb", "httpx"):
        logging.getLogger(name).setLevel(logging.ERROR)


def handle_errors(func: F) -> F:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except SQLSageError as exc:
            state = click.get_current_context().find_object(CliState)
            if state is not None and state.verbose >= 2:
                raise
            err_console.print(f"[bold red]Error:[/] {exc}")
            sys.exit(1)

    return wrapper  # type: ignore[return-value]


def pipeline_options(func: F) -> F:
    """Options shared by ``query`` and ``chat`` that map onto config overrides."""
    options = [
        click.option(
            "--strategy",
            help="Retrieval strategy: hybrid, dense, bm25, full (or a plugin retriever).",
        ),
        click.option("--model", help="LLM model name (overrides llm.model)."),
        click.option("--examples", type=click.Path(dir_okay=False), help="Few-shot example bank."),
        click.option("--no-correction", is_flag=True, help="Disable self-correction retries."),
        click.option("--no-few-shot", is_flag=True, help="Disable few-shot examples."),
        click.option("--no-explain", is_flag=True, help="Skip the natural-language explanation."),
        click.option("--row-limit", type=int, help="Maximum rows fetched (execution.row_limit)."),
    ]
    for option in reversed(options):
        func = option(func)
    return func


def overrides_from(opts: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if opts.get("strategy"):
        overrides["retrieval.strategy"] = opts["strategy"]
    if opts.get("model"):
        overrides["llm.model"] = opts["model"]
    if opts.get("examples"):
        overrides["generation.examples_path"] = opts["examples"]
    if opts.get("no_correction"):
        overrides["correction.enabled"] = False
    if opts.get("no_few_shot"):
        overrides["generation.few_shot"] = False
    if opts.get("no_explain"):
        overrides["generation.explain_results"] = False
    if opts.get("row_limit"):
        overrides["execution.row_limit"] = opts["row_limit"]
    return overrides


def build_pipeline(config: SQLSageConfig, db_url: str) -> Any:
    from sqlsage.core.pipeline import Pipeline

    with console.status("Loading index and models...", spinner="dots"):
        return Pipeline.from_config(config, db_url)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    help="Config file (default: $SQLSAGE_CONFIG or ./config.yaml).",
)
@click.option("-v", "--verbose", count=True, help="-v: info logs, -vv: debug logs + tracebacks.")
@click.option("--json-logs", is_flag=True, help="Emit logs as JSON lines on stderr.")
@click.version_option(__version__, prog_name="sqlsage")
@click.pass_context
def cli(ctx: click.Context, config_path: str | None, verbose: int, json_logs: bool) -> None:
    """SQLSage: ask questions about your database in plain English, fully locally."""
    _quiet_third_party(verbose)
    level = "WARNING" if verbose == 0 else ("INFO" if verbose == 1 else "DEBUG")
    configure_logging(level, json_output=json_logs)
    ctx.obj = CliState(config_path=config_path, verbose=verbose)


@cli.command()
@click.argument("db_url")
@click.option("--force", is_flag=True, help="Rebuild even if the index is up to date.")
@click.pass_obj
@handle_errors
def index(state: CliState, db_url: str, force: bool) -> None:
    """Introspect a database and build its schema indexes."""
    from sqlsage.core.registry import default_registry
    from sqlsage.ui import status_table

    config = state.config()
    registry = default_registry()
    llm = (
        registry.create("llm", config.llm.provider, config)
        if config.index.describe_with_llm
        else None
    )
    indexer = registry.create("indexer", config.components.indexer, config, db_url=db_url, llm=llm)
    try:
        with console.status("Indexing (the first run downloads the embedding model)..."):
            status = indexer.index(force=force)  # type: ignore[attr-defined]
    finally:
        close = getattr(indexer, "close", None)
        if callable(close):
            close()
    if status.reused:
        console.print(f"[green]Index is up to date[/] ({status.elapsed_ms / 1000:.2f}s).")
    else:
        console.print(f"[green]Indexed[/] in {status.elapsed_ms / 1000:.1f}s.")
    console.print(status_table([status]))


@cli.command()
@click.argument("db_url")
@click.argument("question")
@pipeline_options
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
@click.option("--hide-sql", is_flag=True, help="Do not print the generated SQL.")
@click.option("--max-rows", default=20, show_default=True, help="Rows to display.")
@click.pass_obj
@handle_errors
def query(
    state: CliState,
    db_url: str,
    question: str,
    as_json: bool,
    hide_sql: bool,
    max_rows: int,
    **opts: Any,
) -> None:
    """Answer one QUESTION about the database at DB_URL."""
    from sqlsage.ui import render_result

    config = state.config(overrides_from(opts))
    with build_pipeline(config, db_url) as pipeline, console.status("Thinking...", spinner="dots"):
        result = pipeline.query(question)
    if as_json:
        click.echo(result.model_dump_json(indent=2))
    else:
        render_result(console, result, show_sql=not hide_sql, max_rows=max_rows, show_attempts=True)
    if not result.success:
        sys.exit(1)


CHAT_HELP = """[bold]Commands[/]
  /schema \\[table]  list tables, or show one table's definition
  /sql             show the SQL (and attempts) of the last answer
  /history         show the conversation so far
  /clear           forget the conversation
  /help            this help
  /quit            exit (also /exit, Ctrl-D)
Anything else is a question. Follow-ups like "and in 2010?" use the conversation."""


@cli.command()
@click.argument("db_url")
@pipeline_options
@click.option("--max-rows", default=20, show_default=True, help="Rows to display.")
@click.pass_obj
@handle_errors
def chat(state: CliState, db_url: str, max_rows: int, **opts: Any) -> None:
    """Interactive conversation with the database at DB_URL."""
    from sqlsage.core.types import QueryResult
    from sqlsage.index.indexer import mask_url
    from sqlsage.memory import ConversationMemory
    from sqlsage.ui import attempts_table, render_result, schema_overview, sql_panel, table_ddl

    config = state.config(overrides_from(opts))
    with build_pipeline(config, db_url) as pipeline:
        memory = ConversationMemory(config.memory.max_turns)
        last: QueryResult | None = None
        console.print(
            f"Connected to [bold]{mask_url(db_url)}[/] "
            f"({len(pipeline.schema.tables)} tables, model {config.llm.model}). "
            "Type [bold]/help[/] for commands."
        )
        while True:
            try:
                line = console.input("[bold cyan]sqlsage>[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue
            if line.startswith("/"):
                name, _, arg = line[1:].partition(" ")
                name, arg = name.lower(), arg.strip()
                if name in ("quit", "exit", "q"):
                    break
                if name == "clear":
                    memory.clear()
                    console.print("[dim]Conversation cleared.[/]")
                elif name == "schema":
                    if arg:
                        table = pipeline.schema.table(arg)
                        if table is None:
                            console.print(f"[red]No table named {arg!r}.[/]")
                        else:
                            console.print(table_ddl(table, pipeline.schema.dialect))
                    else:
                        console.print(schema_overview(pipeline.schema))
                elif name == "sql":
                    if last is None or not last.sql:
                        console.print("[dim]No query yet.[/]")
                    else:
                        console.print(sql_panel(last.sql))
                        if last.correction_attempts or not last.success:
                            console.print(attempts_table(last))
                elif name == "history":
                    turns = memory.turns
                    if not turns:
                        console.print("[dim]No conversation yet.[/]")
                    for i, turn in enumerate(turns, 1):
                        console.print(f"[bold]{i}.[/] {turn.standalone_question}")
                elif name == "help":
                    console.print(CHAT_HELP)
                else:
                    console.print(f"[red]Unknown command /{name}.[/] Type /help.")
                continue
            try:
                with console.status("Thinking...", spinner="dots"):
                    last = pipeline.query(line, memory=memory)
            except KeyboardInterrupt:
                console.print("[dim]Cancelled.[/]")
                continue
            except SQLSageError as exc:
                console.print(f"[bold red]Error:[/] {exc}")
                continue
            render_result(console, last, show_sql=False, max_rows=max_rows)


@cli.command()
@click.argument("db_url", required=False)
@click.pass_obj
@handle_errors
def status(state: CliState, db_url: str | None) -> None:
    """Show index status for DB_URL, or for every indexed database."""
    from sqlsage.index.indexer import DefaultIndexer
    from sqlsage.ui import status_table

    config = state.config()
    if db_url:
        with DefaultIndexer(db_url, config) as indexer:
            statuses = [indexer.status()]
    else:
        statuses = list_indexed(config)
        if not statuses:
            console.print(f"No indexed databases in {Path(config.index.dir).resolve()}.")
            console.print("Index one with: [bold]sqlsage index <db_url>[/]")
            return
    console.print(status_table(statuses))


def list_indexed(config: SQLSageConfig) -> list[Any]:
    """Statuses read from every manifest under ``index.dir`` (no database access)."""
    from sqlsage.core.types import IndexStatus

    root = Path(config.index.dir).expanduser()
    statuses = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        statuses.append(
            IndexStatus(
                db_url=manifest.get("db_url", "?"),
                index_dir=str(manifest_path.parent),
                indexed=True,
                schema_hash=manifest.get("schema_hash"),
                tables=manifest.get("tables", 0),
                columns=manifest.get("columns", 0),
                documents=manifest.get("documents", 0),
                sampled_columns=manifest.get("sampled_columns", 0),
                embedding_model=manifest.get("settings", {}).get("embedding_model"),
                indexed_at=manifest.get("indexed_at"),
            )
        )
    return statuses


@cli.command("eval")
@click.option(
    "--dataset",
    type=click.Choice(["spider", "bird", "custom"]),
    required=True,
    help="Benchmark format.",
)
@click.option(
    "--path",
    "data_path",
    type=click.Path(exists=True),
    required=True,
    help="Spider/BIRD root directory, or a custom YAML/JSON file.",
)
@click.option("--split", default="dev", show_default=True, help="Dataset split.")
@click.option("--limit", type=int, help="Evaluate at most N examples.")
@click.option("--seed", type=int, help="Shuffle with this seed before --limit.")
@click.option("--db-id", "db_ids", multiple=True, help="Only these databases (repeatable).")
@click.option(
    "--ablation",
    "ablations",
    multiple=True,
    help="Configurations to compare (repeatable, or 'all'). Default: full.",
)
@click.option(
    "--linking-only",
    is_flag=True,
    help="Measure schema linking only (no LLM needed): recall, tokens, latency.",
)
@click.option("--no-evidence", is_flag=True, help="BIRD: do not append the evidence hint.")
@click.option(
    "--output",
    "output_dir",
    type=click.Path(file_okay=False),
    default="eval_results",
    show_default=True,
)
@click.pass_obj
@handle_errors
def eval_cmd(
    state: CliState,
    dataset: str,
    data_path: str,
    split: str,
    limit: int | None,
    seed: int | None,
    db_ids: tuple[str, ...],
    ablations: tuple[str, ...],
    linking_only: bool,
    no_evidence: bool,
    output_dir: str,
) -> None:
    """Evaluate on Spider, BIRD or a custom question set (see README: Evaluation)."""
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn

    from sqlsage.evaluation import ABLATIONS, load_dataset, run_evaluation

    config = state.config()
    examples = load_dataset(
        dataset, data_path, split=split, use_evidence=not no_evidence, db_ids=db_ids or None
    )
    names = list(ABLATIONS) if "all" in ablations else list(ablations or ["full"])
    console.print(
        f"Evaluating [bold]{len(examples)}[/] {dataset} examples"
        + (f" (limit {limit})" if limit else "")
        + f" on: {', '.join(names)}"
        + (" [dim](linking only)[/]" if linking_only else "")
    )
    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tasks: dict[str, Any] = {}

        def on_progress(ablation: str, done: int, total: int) -> None:
            if ablation not in tasks:
                tasks[ablation] = progress.add_task(ablation, total=total)
            progress.update(tasks[ablation], completed=done)

        report = run_evaluation(
            config,
            examples,
            ablations=names,
            limit=limit,
            seed=seed,
            linking_only=linking_only,
            output_dir=Path(output_dir),
            dataset_name=f"{dataset}:{split}" if dataset != "custom" else Path(data_path).stem,
            progress=on_progress,
        )
    console.print(report.markdown_summary())
    console.print(f"\nReports written to [bold]{report.output_dir}[/] (report.json, report.md).")


@cli.command()
@click.option("--host", help="Bind address (default: server.host).")
@click.option("--port", type=int, help="Port (default: server.port).")
@click.pass_obj
@handle_errors
def serve(state: CliState, host: str | None, port: int | None) -> None:
    """Run the HTTP API (needs the [api] extra)."""
    try:
        import uvicorn

        from sqlsage.api.app import create_app
    except ImportError as exc:
        raise SQLSageError(
            f"The API needs extra packages ({exc}). Install with: pip install 'sqlsage[api]'"
        ) from exc
    config = state.config()
    uvicorn.run(
        create_app(config),
        host=host or config.server.host,
        port=port or config.server.port,
        log_level="info" if state.verbose else "warning",
    )


def main() -> None:
    cli(prog_name="sqlsage")


if __name__ == "__main__":
    main()

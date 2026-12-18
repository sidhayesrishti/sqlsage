"""Static read-only guard: the first of three independent safety layers.

1. **This guard** parses the query with sqlglot and rejects anything that is
   not exactly one ``SELECT`` / ``WITH ... SELECT`` / set operation, or that
   contains a write anywhere in its tree (data-modifying CTEs, ``SELECT INTO``,
   row locks) or calls a known side-effecting function.
2. **A read-only connection** (SQLite ``mode=ro`` + ``PRAGMA query_only``;
   Postgres ``default_transaction_read_only`` + ``SET TRANSACTION READ ONLY``),
   so the database itself refuses writes even if the guard had a bug.
3. **Resource limits**: statement timeout and a row cap.

The guard is an *allowlist* at the root (only query nodes are accepted) plus a
*denylist* walk of the whole tree, because several dangerous constructs —
``WITH d AS (DELETE ... RETURNING *) SELECT ...``, ``SELECT * INTO t ...``,
``SELECT ... FOR UPDATE`` — still parse as a ``Select`` at the root.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sqlsage.core.errors import UnsafeQueryError


def _node_types(*names: str) -> tuple[type[exp.Expression], ...]:
    # getattr keeps us robust across sqlglot versions that add/rename classes.
    return tuple(t for n in names if isinstance(t := getattr(exp, n, None), type))


#: Statement roots we accept. ``Subquery`` covers a fully parenthesised query.
ALLOWED_ROOTS = _node_types("Select", "SetOperation", "Union", "Intersect", "Except", "Subquery")

#: Node types that must not appear anywhere in the tree.
FORBIDDEN_NODES = _node_types(
    # DML
    "Insert", "Update", "Delete", "Merge",
    # DDL
    "Create", "Drop", "Alter", "AlterTable", "TruncateTable", "Comment", "RenameTable",
    # Engine / session control
    "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Set", "Use",
    "Analyze", "Copy", "Grant", "Revoke", "LoadData", "Command",
    # Writes or locks hidden inside a SELECT
    "Into", "Lock",
)  # fmt: skip

#: Side-effecting / file-system / network functions (lower-case).
FORBIDDEN_FUNCTIONS = frozenset(
    {
        # SQLite
        "load_extension", "writefile", "readfile", "edit", "fts3_tokenizer",
        # PostgreSQL: file system, large objects, remote connections
        "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
        "lo_import", "lo_export", "lo_unlink", "lo_create", "lo_from_bytea", "lo_put",
        "dblink", "dblink_exec", "dblink_connect",
        # PostgreSQL: server / session state
        "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf", "pg_rotate_logfile",
        "set_config", "pg_switch_wal", "pg_create_restore_point",
        # PostgreSQL: sequences mutate state even inside SELECT
        "nextval", "setval",
    }
)  # fmt: skip
FORBIDDEN_FUNCTION_PREFIXES = ("pg_advisory", "lo_", "dblink", "pg_promote")


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def check_read_only(sql: str, dialect: str) -> exp.Expression:
    """Return the parsed statement if ``sql`` is a single read-only query.

    Raises:
        UnsafeQueryError: with a human-readable reason (also fed back to the LLM
            by the correction loop, so it is phrased as an instruction).
    """
    if not sql or not sql.strip():
        raise UnsafeQueryError("Empty query.", sql)

    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as exc:
        raise UnsafeQueryError(f"Query could not be parsed: {exc}", sql) from exc

    if not statements:
        raise UnsafeQueryError("No SQL statement found (only comments or semicolons).", sql)
    if len(statements) > 1:
        raise UnsafeQueryError(
            f"Expected exactly one statement, found {len(statements)}. "
            "Only a single SELECT query is allowed.",
            sql,
        )

    statement = statements[0]
    if not isinstance(statement, ALLOWED_ROOTS):
        kind = statement.key.upper() if statement.key != "command" else _command_name(statement)
        raise UnsafeQueryError(
            f"Only SELECT / WITH queries are allowed; got a {kind} statement.", sql
        )

    for node in statement.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeQueryError(
                f"Query contains a forbidden {_describe(node)} clause; "
                "only read-only SELECT queries are allowed.",
                sql,
            )
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
                raise UnsafeQueryError(f"Function {name}() is not allowed.", sql)

    return statement


def is_read_only(sql: str, dialect: str) -> bool:
    try:
        check_read_only(sql, dialect)
    except UnsafeQueryError:
        return False
    return True


def _command_name(node: exp.Expression) -> str:
    return str(node.this).split()[0].upper() if node.this else "COMMAND"


def _describe(node: exp.Expression) -> str:
    if isinstance(node, exp.Command):
        return _command_name(node)
    if node.key == "into":
        return "SELECT ... INTO"
    if node.key == "lock":
        return "row-locking (FOR UPDATE/SHARE)"
    return node.key.upper()

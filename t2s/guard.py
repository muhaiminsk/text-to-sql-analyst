"""Checks a SQL string before it is allowed near the database.

The guard parses the SQL and rebuilds it from the syntax tree, so what runs
is the parsed statement, not the text a model or a user typed. It allows a
single read-only query over known tables, refuses personal-data columns,
refuses functions that read files or the network, and adds a row limit.
"""
from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

logging.getLogger("sqlglot").setLevel(logging.ERROR)  # parse fallbacks are handled below

MAX_ROWS = 1000
FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                   exp.Command, exp.Copy, exp.Pragma, exp.Set, exp.Attach, exp.Detach,
                   exp.Merge, exp.TruncateTable, exp.Use, exp.Transaction, exp.Commit,
                   exp.Rollback, exp.Into)
FORBIDDEN_FUNCTIONS = {"read_csv", "read_csv_auto", "read_parquet", "read_json",
                       "read_json_auto", "read_text", "read_blob", "glob", "getenv",
                       "current_setting", "duckdb_settings", "duckdb_secrets", "pg_read_file",
                       "sniff_csv", "parquet_scan", "csv_scan", "query", "query_table",
                       "system", "load_extension"}


class GuardError(ValueError):
    """The SQL was refused. The message says why, in words a model can act on."""


def check(sql: str, tables: dict[str, list[str]], blocked_columns: set[str],
          max_rows: int = MAX_ROWS) -> str:
    """Return a safe, limited version of ``sql`` or raise GuardError.

    ``tables`` maps each allowed table to its column names.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise GuardError(f"could not parse the SQL: {str(exc).splitlines()[0]}") from exc
    if len(statements) != 1:
        raise GuardError(f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise GuardError(f"only SELECT queries are allowed, got {type(tree).__name__.upper()}")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise GuardError(f"{type(node).__name__.upper()} is not allowed")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in FORBIDDEN_FUNCTIONS or name.startswith(("read_", "pg_", "duckdb_")):
                raise GuardError(f"function {name}() is not allowed")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    used: list[str] = []
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise GuardError("table functions and file paths are not allowed in FROM")
        name = table.name.lower()
        if table.db or table.catalog:
            raise GuardError(f"schema-qualified table '{table.sql()}' is not allowed")
        if name in cte_names:
            continue
        if name not in tables:
            raise GuardError(f"unknown table '{name}'")
        used.append(name)

    for column in tree.find_all(exp.Column):
        if column.name.lower() in blocked_columns:
            raise GuardError(f"column '{column.name}' holds personal data and is not available")
    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue  # COUNT(*) returns no column values
        owner = star.parent.table.lower() if isinstance(star.parent, exp.Column) else None
        scope = [owner] if owner in tables else used
        hidden = sorted({c for t in scope for c in tables.get(t, [])} & blocked_columns)
        if hidden:
            raise GuardError("SELECT * would return personal-data columns "
                             f"({', '.join(hidden)}); list the columns you need")

    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        try:
            current = int(limit.expression.this)
        except (AttributeError, ValueError, TypeError):
            raise GuardError("LIMIT must be a plain number") from None
    if current is None or current > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb")

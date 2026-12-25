"""Guard, then execute, with a time limit."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import duckdb

from . import db, guard


@dataclass
class Result:
    sql: str               # the statement that actually ran
    columns: list[str]
    rows: list[tuple]


class QueryError(RuntimeError):
    """The database refused or failed the query."""


def allowed_tables(con: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    return {t: [c for c, _ in cols] for t, cols in db.schema(con).items()}


def execute(con: duckdb.DuckDBPyConnection, sql: str, timeout: float = 10.0) -> Result:
    safe = guard.check(sql, allowed_tables(con), db.BLOCKED_COLUMNS)
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(safe)
        rows = cursor.fetchall()
        columns = [d[0] for d in cursor.description]
    except duckdb.Error as exc:
        raise QueryError(str(exc).splitlines()[0]) from exc
    finally:
        timer.cancel()
    return Result(safe, columns, rows)

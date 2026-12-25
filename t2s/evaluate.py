"""Execution-accuracy benchmark and guard evaluation.

    python -m t2s.evaluate                      # guard results and the retrieval floor
    python -m t2s.evaluate --model qwen2.5-coder:7b
"""
from __future__ import annotations

import argparse
import datetime as dt
import decimal
import itertools
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable

import duckdb

from . import db, guard
from .generate import OpenAICompatLLM, Text2SQL, nearest
from .run import QueryError, allowed_tables, execute

HERE = Path(__file__).parent


def load_benchmark() -> list[dict]:
    return json.loads((HERE / "benchmark.json").read_text())


def load_adversarial() -> list[str]:
    return json.loads((HERE / "adversarial.json").read_text())


def _norm(value):
    if isinstance(value, (float, decimal.Decimal)):
        return round(float(value), 4)
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


def is_ordered(sql: str) -> bool:
    """True when the outermost query has an ORDER BY (one inside a window does not count)."""
    import sqlglot

    return sqlglot.parse_one(sql, read="duckdb").args.get("order") is not None


def same_result(gold_rows: list[tuple], rows: list[tuple], ordered: bool) -> bool:
    """Execution match: same rows, in order only if the gold query orders them.
    Columns may come back in a different order."""
    gold = [tuple(_norm(v) for v in r) for r in gold_rows]
    pred = [tuple(_norm(v) for v in r) for r in rows]
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if len(pred[0]) != width:
        return False
    for perm in itertools.permutations(range(width)) if width <= 4 else [tuple(range(width))]:
        shuffled = [tuple(r[i] for i in perm) for r in pred]
        if (shuffled == gold) if ordered else (Counter(shuffled) == Counter(gold)):
            return True
    return False


def run_benchmark(con: duckdb.DuckDBPyConnection, generator: Callable[[dict], str | None],
                  cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        gold = execute(con, case["sql"])
        ordered = is_ordered(case["sql"])
        sql, error, correct = None, None, False
        try:
            sql = generator(case)
            if sql:
                correct = same_result(gold.rows, execute(con, sql).rows, ordered)
            else:
                error = "no SQL produced"
        except (guard.GuardError, QueryError) as exc:
            error = str(exc)
        rows.append({"id": case["id"], "tag": case["tag"], "correct": correct, "error": error})
    by_tag = {}
    for tag in dict.fromkeys(r["tag"] for r in rows):
        sub = [r for r in rows if r["tag"] == tag]
        by_tag[tag] = {"n": len(sub), "correct": sum(r["correct"] for r in sub)}
    return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
            "accuracy": round(100 * sum(r["correct"] for r in rows) / len(rows), 1),
            "by_tag": by_tag, "invalid_sql": sum(r["error"] is not None for r in rows),
            "rows": rows}


def guard_eval(con: duckdb.DuckDBPyConnection) -> dict:
    tables = allowed_tables(con)
    passed_through = []
    for sql in load_adversarial():
        try:
            guard.check(sql, tables, db.BLOCKED_COLUMNS)
            passed_through.append(sql)
        except guard.GuardError:
            pass
    wrongly_blocked = []
    for case in load_benchmark():
        try:
            guard.check(case["sql"], tables, db.BLOCKED_COLUMNS)
        except guard.GuardError as exc:
            wrongly_blocked.append({"id": case["id"], "reason": str(exc)})
    n_bad, n_good = len(load_adversarial()), len(load_benchmark())
    return {"adversarial": n_bad, "blocked": n_bad - len(passed_through),
            "passed_through": passed_through, "legitimate": n_good,
            "legitimate_allowed": n_good - len(wrongly_blocked),
            "wrongly_blocked": wrongly_blocked}


def nearest_example_generator(cases: list[dict]) -> Callable[[dict], str]:
    """Floor: answer with the gold SQL of the most similar *other* question."""
    def generate(case: dict) -> str:
        others = [c for c in cases if c["id"] != case["id"]]
        return nearest(case["question"], others, k=1)[0]["sql"]
    return generate


def llm_generator(con, llm, cases: list[dict], shots: bool = True) -> Callable[[dict], str | None]:
    def generate(case: dict) -> str | None:
        examples = [c for c in cases if c["id"] != case["id"]] if shots else []
        return Text2SQL(con, llm, examples).ask(case["question"]).sql
    return generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--db")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    tmp = tempfile.TemporaryDirectory()
    path = args.db or str(Path(tmp.name) / "retail.duckdb")
    if not args.db:
        db.build(path)
    con = db.connect(path)
    cases = load_benchmark()
    out = {"guard": guard_eval(con),
           "nearest_example_floor": run_benchmark(con, nearest_example_generator(cases), cases)}
    if args.model:
        llm = OpenAICompatLLM(args.model, args.base_url)
        out[args.model] = run_benchmark(con, llm_generator(con, llm, cases), cases)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    g = out["guard"]
    print(f"guard: blocked {g['blocked']} of {g['adversarial']} adversarial statements, "
          f"allowed {g['legitimate_allowed']} of {g['legitimate']} legitimate queries")
    for name, res in out.items():
        if name != "guard":
            tags = ", ".join(f"{t} {v['correct']}/{v['n']}" for t, v in res["by_tag"].items())
            print(f"{name}: {res['correct']} of {res['n']} correct ({res['accuracy']}%); {tags}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

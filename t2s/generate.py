"""Question -> SQL with a language model, schema linking, few-shot examples and repair."""
from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

import duckdb

from . import db, guard
from .run import QueryError, Result, execute

SYSTEM = (
    "You translate a question into one DuckDB SQL SELECT statement. Use only the tables and "
    "columns in the schema. Reply with the SQL in a ```sql code block and nothing else."
)
STOP = {"the", "a", "an", "of", "for", "in", "is", "are", "what", "which", "how", "many",
        "each", "and", "to", "by", "from", "were", "was", "we", "have", "there", "their"}


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1",
                 api_key: str = "ollama", timeout: float = 120):
        self.model, self.base_url, self.api_key, self.timeout = model, base_url, api_key, timeout

    def complete(self, system: str, prompt: str) -> str:
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps({"model": self.model, "temperature": 0, "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}]}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)["choices"][0]["message"]["content"]


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower().replace("_", " "))
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in STOP]


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[t] * b[t] for t in a)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def link_tables(question: str, schema: dict[str, list[tuple[str, str]]]) -> list[str]:
    """Tables whose name, columns or description share a word with the question."""
    q = set(tokens(question))
    scored = []
    for table, columns in schema.items():
        words = set(tokens(table + " " + " ".join(c for c, _ in columns) + " "
                           + db.DESCRIPTIONS.get(table, "")))
        scored.append((len(q & words), table))
    hits = [t for score, t in sorted(scored, reverse=True) if score > 0]
    return hits or list(schema)


def nearest(question: str, examples: list[dict], k: int = 3) -> list[dict]:
    q = Counter(tokens(question))
    ranked = sorted(examples, key=lambda e: cosine(q, Counter(tokens(e["question"]))),
                    reverse=True)
    return ranked[:k]


def extract_sql(reply: str) -> str:
    block = re.search(r"```(?:sql)?\s*\n?(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    text = block.group(1) if block else reply
    start = re.search(r"\b(with|select)\b", text, flags=re.IGNORECASE)
    return (text[start.start():] if start else text).strip().rstrip(";").strip()


def build_prompt(question: str, schema_text: str, shots: list[dict]) -> str:
    parts = ["Schema:", schema_text, ""]
    for shot in shots:
        parts += [f"Question: {shot['question']}", f"SQL: {shot['sql']}", ""]
    parts += [f"Question: {question}", "SQL:"]
    return "\n".join(parts)


@dataclass
class Answer:
    question: str
    sql: str | None = None
    result: Result | None = None
    attempts: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None


class Text2SQL:
    def __init__(self, con: duckdb.DuckDBPyConnection, llm: LLM, examples: list[dict] = (),
                 max_repairs: int = 2):
        self.con, self.llm, self.examples, self.max_repairs = con, llm, list(examples), max_repairs
        self.schema = db.schema(con)

    def ask(self, question: str) -> Answer:
        answer = Answer(question)
        tables = link_tables(question, self.schema)
        prompt = build_prompt(question, db.schema_text(self.con, tables),
                              nearest(question, self.examples))
        for _ in range(self.max_repairs + 1):
            sql = extract_sql(self.llm.complete(SYSTEM, prompt))
            try:
                answer.result = execute(self.con, sql)
                answer.sql = answer.result.sql
                answer.attempts.append({"sql": sql, "error": None})
                return answer
            except (guard.GuardError, QueryError) as exc:
                answer.attempts.append({"sql": sql, "error": str(exc)})
                # The error goes back to the model so it can correct itself.
                prompt += f" {sql}\n\nThat query failed: {exc}\nCorrected SQL:"
        return answer

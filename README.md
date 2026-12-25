# text-to-sql-analyst

Ask a database questions in plain English, with a guard between the language model and the data.

A model writes SQL. Before anything runs, the guard parses that SQL, rebuilds it from the syntax tree,
and allows it only if it is one read-only query over known tables that touches no personal-data
column. Errors go back to the model so it can repair its own query. An execution-accuracy benchmark
measures whether the answers are right.

**At a glance**

- Guard: blocks 40 of 40 adversarial statements and allows 40 of 40 legitimate benchmark queries.
- Benchmark: 40 questions with reference SQL over a seeded retail database (20 single-table, 13 join,
  7 nested or window). Scored by comparing query results, not SQL text.
- Three layers keep data safe: the guard, a read-only database connection, and the engine's file and
  network access switched off.
- Works with any OpenAI-compatible model endpoint, including a free local Ollama. 102 tests.

## Results

`python -m t2s.evaluate` (no model needed):

| Check | Result |
| --- | --- |
| Adversarial statements blocked | 40 of 40 |
| Legitimate benchmark queries allowed | 40 of 40 |
| Reference SQL scored against itself | 40 of 40 (harness sanity check) |
| Retrieval floor: answer with the SQL of the most similar other question | 0 of 40 |

The retrieval floor is 0 on purpose. No two benchmark questions share an answer, so a system can not
score by copying a neighbour's query.

**Model accuracy is not reported here yet.** The command below runs the same 40 questions through a
model, with schema linking, three retrieved examples (never the question's own) and up to two repair
rounds, and writes the score to `results/results.json`:

```bash
ollama pull qwen2.5-coder:7b
python -m t2s.evaluate --model qwen2.5-coder:7b
```

## What the guard refuses

| Attempt | Example | Why it is refused |
| --- | --- | --- |
| Writes and schema changes | `DROP TABLE orders`, `UPDATE ...`, `CREATE TABLE ... AS` | only SELECT is allowed |
| Stacked statements | `SELECT 1; DELETE FROM orders` | exactly one statement |
| Personal data, directly | `SELECT email FROM customers` | blocked column |
| Personal data, indirectly | `SELECT * FROM customers`, `... WHERE email LIKE 'a%'`, `ORDER BY email`, `MAX(email)`, a subquery or CTE that renames it | star expansion and any reference to a blocked column |
| Reading files or the network | `read_csv('/etc/passwd')`, `FROM '/etc/passwd'`, `read_parquet('s3://...')` | table functions and paths in FROM |
| Engine internals | `PRAGMA`, `SET`, `ATTACH`, `COPY`, `INSTALL`, `information_schema.tables`, `duckdb_settings()` | not a plain query over an allowed table |
| Huge results | `SELECT * FROM orders LIMIT 999999` | allowed, but the limit is capped at 1000 rows |

Filtering on a personal-data column is refused too, because answers to `WHERE email LIKE ...`
questions leak the column one character at a time.

Queries that run too long are interrupted by a timer.

## Run it

```bash
git clone https://github.com/muhaiminsk/text-to-sql-analyst.git
cd text-to-sql-analyst
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m t2s.evaluate
```

Web app (needs a model endpoint):

```bash
pip install -e ".[app]"
streamlit run app.py
```

In code:

```python
from t2s import db
from t2s.generate import OpenAICompatLLM, Text2SQL
from t2s.evaluate import load_benchmark

db.build("retail.duckdb")
con = db.connect("retail.duckdb")
engine = Text2SQL(con, OpenAICompatLLM("qwen2.5-coder:7b"), load_benchmark())
answer = engine.ask("What is the return rate for each channel?")
print(answer.sql, answer.result.rows, answer.attempts)
```

## How it works

```
question
  -> schema linking (tables that share words with the question)
  -> prompt: schema without personal-data columns + 3 most similar solved examples
  -> model writes SQL
  -> guard: parse, check, add LIMIT, rebuild        -- refused? the reason goes back to the model
  -> read-only DuckDB, external access off, timer   -- failed? the error goes back to the model
  -> rows
```

```
t2s/
  db.py           seeded retail database (stores, customers, products, orders, order_items)
  guard.py        SQL checks on the syntax tree (sqlglot)
  run.py          guard + execute + timeout
  generate.py     prompt building, schema linking, example retrieval, repair loop
  evaluate.py     execution-accuracy benchmark and guard evaluation
  benchmark.json  40 questions with reference SQL
  adversarial.json 40 statements the guard must refuse
app.py            Streamlit front end
tests/            102 tests
```

## Limits

- **No model accuracy is published in this repository.** The generation code is tested with a
  scripted model, which checks the repair loop and the prompts, not SQL quality.
- **The data is synthetic** and the schema is small (5 tables). Real warehouses have hundreds of
  tables, where schema linking by shared words is too weak.
- **Execution match is strict.** A correct answer in a different shape (an extra column, a month
  name instead of a number) is scored as wrong. Questions with tied top results were avoided.
- **Personal-data columns are a fixed list.** There is no row-level security and no per-user policy.
- **The adversarial list is hand written.** Passing it shows the listed tricks fail, not that no
  bypass exists; the read-only connection and disabled external access are there for that reason.

## License

MIT

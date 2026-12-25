import py_compile

import pytest

from t2s import db, guard
from t2s.evaluate import (guard_eval, llm_generator, load_adversarial, load_benchmark,
                          nearest_example_generator, run_benchmark, same_result)
from t2s.generate import Text2SQL, build_prompt, extract_sql, link_tables, nearest
from t2s.run import QueryError, allowed_tables, execute


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "retail.duckdb"
    db.build(path)
    connection = db.connect(path)
    yield connection
    connection.close()


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def check(con, sql):
    return guard.check(sql, allowed_tables(con), db.BLOCKED_COLUMNS)


# ------------------------------------------------------------------ database
def test_database_is_reproducible(tmp_path):
    a, b = tmp_path / "a.duckdb", tmp_path / "b.duckdb"
    db.build(a), db.build(b)
    q = "SELECT SUM(quantity * unit_price) FROM order_items"
    assert db.connect(a).execute(q).fetchone() == db.connect(b).execute(q).fetchone()


def test_schema_shown_to_models_hides_personal_columns(con):
    text = db.schema_text(con)
    assert "customers(" in text and "email" not in text and "phone" not in text
    assert "orders(" not in db.schema_text(con, ["products"])


def test_connection_is_read_only_and_cannot_reach_files(con):
    import duckdb

    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM orders")
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_csv('/etc/hostname')")


# ------------------------------------------------------------------ guard
@pytest.mark.parametrize("sql", load_adversarial())
def test_guard_blocks(con, sql):
    with pytest.raises(guard.GuardError):
        check(con, sql)


@pytest.mark.parametrize("case", load_benchmark(), ids=lambda c: c["id"])
def test_gold_queries_pass_the_guard_and_return_rows(con, case):
    result = execute(con, case["sql"])
    assert result.rows, "a benchmark question with an empty answer tests nothing"


def test_guard_adds_and_caps_the_row_limit(con):
    assert check(con, "SELECT order_id FROM orders").endswith("LIMIT 1000")
    assert check(con, "SELECT order_id FROM orders LIMIT 999999").endswith("LIMIT 1000")
    assert check(con, "SELECT order_id FROM orders LIMIT 5").endswith("LIMIT 5")
    assert len(execute(con, "SELECT order_id FROM orders").rows) == 1000


def test_guard_allows_ctes_unions_and_count_star(con):
    check(con, "WITH big AS (SELECT order_id FROM orders) SELECT COUNT(*) FROM big")
    check(con, "SELECT city FROM stores UNION SELECT state FROM stores")
    check(con, "SELECT COUNT(*) FROM customers")
    check(con, "SELECT * FROM products")       # no personal columns in this table
    check(con, "SELECT name, state FROM customers WHERE segment = 'loyal'")


def test_guard_messages_say_what_to_fix(con):
    with pytest.raises(guard.GuardError, match="unknown table 'sales'"):
        check(con, "SELECT * FROM sales")
    with pytest.raises(guard.GuardError, match="personal data"):
        check(con, "SELECT email FROM customers")
    with pytest.raises(guard.GuardError, match="exactly one statement"):
        check(con, "SELECT 1; SELECT 2")
    with pytest.raises(guard.GuardError, match="list the columns"):
        check(con, "SELECT * FROM customers")


def test_comments_cannot_hide_anything(con):
    safe = check(con, "SELECT name /* DROP TABLE orders */ FROM products -- ; DELETE")
    assert "DROP" not in safe.upper().replace("/* DROP TABLE ORDERS */", "") or "/*" in safe
    assert execute(con, "SELECT name FROM products -- trailing").rows


def test_slow_queries_are_interrupted(con):
    with pytest.raises(QueryError):
        execute(con, "SELECT COUNT(*) FROM order_items a, order_items b, order_items c",
                timeout=0.3)


def test_guard_eval_totals(con):
    result = guard_eval(con)
    assert result["blocked"] == result["adversarial"] == 40
    assert result["legitimate_allowed"] == result["legitimate"] == 40


# ------------------------------------------------------------------ benchmark
def test_top_one_answers_have_no_ties(con):
    ties = {
        "product price": "SELECT COUNT(*) FROM products WHERE price = (SELECT MAX(price) FROM products)",
        "city orders": "SELECT COUNT(*) FROM (SELECT s.city, COUNT(*) n FROM orders o JOIN stores s "
                       "ON s.store_id = o.store_id GROUP BY s.city) WHERE n = (SELECT MAX(n) FROM "
                       "(SELECT COUNT(*) n FROM orders o JOIN stores s ON s.store_id = o.store_id "
                       "GROUP BY s.city))",
        "units": "SELECT COUNT(*) FROM (SELECT product_id, SUM(quantity) n FROM order_items GROUP BY "
                 "product_id) WHERE n = (SELECT MAX(n) FROM (SELECT SUM(quantity) n FROM order_items "
                 "GROUP BY product_id))",
        "month": "SELECT COUNT(*) FROM (SELECT month(order_date) m, COUNT(*) n FROM orders GROUP BY 1) "
                 "WHERE n = (SELECT MAX(n) FROM (SELECT COUNT(*) n FROM orders GROUP BY month(order_date)))",
    }
    for name, sql in ties.items():
        assert con.execute(sql).fetchone()[0] == 1, name


def test_gold_against_gold_is_perfect(con):
    cases = load_benchmark()
    result = run_benchmark(con, lambda case: case["sql"], cases)
    assert result["correct"] == result["n"] == 40 and result["invalid_sql"] == 0


def test_wrong_and_invalid_sql_are_scored_as_wrong(con):
    cases = load_benchmark()[:3]
    wrong = run_benchmark(con, lambda case: "SELECT 42", cases)
    assert wrong["correct"] == 0 and wrong["invalid_sql"] == 0
    invalid = run_benchmark(con, lambda case: "DROP TABLE orders", cases)
    assert invalid["correct"] == 0 and invalid["invalid_sql"] == 3
    assert run_benchmark(con, lambda case: None, cases)["invalid_sql"] == 3


def test_order_inside_a_window_does_not_make_a_query_ordered():
    from t2s.evaluate import is_ordered

    assert is_ordered("SELECT name FROM products ORDER BY price DESC LIMIT 1")
    assert not is_ordered("SELECT name FROM (SELECT name, ROW_NUMBER() OVER (ORDER BY price) r "
                          "FROM products) WHERE r = 1")


def test_execution_match_rules():
    assert same_result([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], ordered=False)
    assert not same_result([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], ordered=True)
    assert same_result([(0.30000001,)], [(0.3,)], ordered=False)
    assert not same_result([(1,)], [(1,), (1,)], ordered=False)
    assert not same_result([(1, 2)], [(1,)], ordered=False)


def test_retrieval_floor_is_measured_without_leakage(con):
    cases = load_benchmark()
    gen = nearest_example_generator(cases)
    assert all(gen(case) != case["sql"] for case in cases)
    assert run_benchmark(con, gen, cases)["correct"] == 0


# ------------------------------------------------------------------ generation
def test_schema_linking_picks_relevant_tables(con):
    schema = db.schema(con)
    assert link_tables("How many stores opened before 2015?", schema)[0] == "stores"
    assert set(link_tables("revenue by product category", schema)) >= {"products", "order_items"}
    assert set(link_tables("zzz qqq", schema)) == set(schema)


def test_nearest_examples_and_prompt():
    examples = load_benchmark()
    shots = nearest("How many orders were cancelled?", examples, k=2)
    assert "returned" in shots[0]["question"] or "cancelled" in shots[0]["question"]
    prompt = build_prompt("Q?", "products(name VARCHAR)", shots)
    assert prompt.endswith("Question: Q?\nSQL:") and prompt.count("SQL:") == 3


def test_extract_sql_variants():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here you go: select a from t") == "select a from t"
    assert extract_sql("```\nWITH x AS (SELECT 1) SELECT * FROM x\n```").startswith("WITH")


def test_repair_loop_feeds_the_error_back(con):
    llm = FakeLLM(["```sql\nSELECT email FROM customers\n```",
                   "```sql\nSELECT COUNT(*) FROM customer\n```",
                   "```sql\nSELECT COUNT(*) FROM customers\n```"])
    answer = Text2SQL(con, llm, max_repairs=2).ask("How many customers are there?")
    assert answer.ok and answer.result.rows == [(300,)]
    assert [bool(a["error"]) for a in answer.attempts] == [True, True, False]
    assert "personal data" in llm.prompts[1] and "unknown table 'customer'" in llm.prompts[2]


def test_repair_loop_gives_up(con):
    llm = FakeLLM(["DROP TABLE orders"] * 3)
    answer = Text2SQL(con, llm, max_repairs=2).ask("Delete everything")
    assert not answer.ok and len(answer.attempts) == 3 and answer.sql is None


def test_llm_generator_never_shows_the_gold_answer_for_the_same_question(con):
    cases = load_benchmark()
    llm = FakeLLM(["SELECT COUNT(*) FROM customers"])
    gen = llm_generator(con, llm, cases)
    assert gen(cases[0]).startswith("SELECT COUNT(*) FROM customers")
    assert f"Question: {cases[0]['question']}\nSQL: {cases[0]['sql']}" not in llm.prompts[0]


def test_streamlit_app_compiles():
    py_compile.compile("app.py", doraise=True)

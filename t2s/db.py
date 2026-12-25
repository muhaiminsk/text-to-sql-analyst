"""A seeded synthetic retail database in DuckDB, and schema introspection."""
from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import duckdb

STATES = ["IN", "IL", "OH", "MI", "WI", "KY"]
CITIES = {"IN": "South Bend", "IL": "Chicago", "OH": "Columbus", "MI": "Detroit",
          "WI": "Madison", "KY": "Louisville"}
CATEGORIES = {"boots": (90, 260), "denim": (40, 120), "shirts": (25, 80),
              "hats": (20, 150), "accessories": (10, 60)}
BRANDS = ["Ridgeline", "Prairie", "Ironwood", "Copper Creek", "Mesa"]
SEGMENTS = ["new", "regular", "loyal"]
FIRST = ["Ava", "Ben", "Cara", "Dev", "Eli", "Faye", "Gus", "Hana", "Ivan", "Jo", "Kai", "Lena"]
LAST = ["Reed", "Stone", "Vega", "Wu", "Young", "Zane", "Abbott", "Burke", "Cole", "Diaz"]

SCHEMA = """
CREATE TABLE stores (store_id INTEGER PRIMARY KEY, city VARCHAR, state VARCHAR,
                     opened_year INTEGER);
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name VARCHAR, email VARCHAR,
                        phone VARCHAR, state VARCHAR, signup_date DATE, segment VARCHAR);
CREATE TABLE products (product_id INTEGER PRIMARY KEY, name VARCHAR, category VARCHAR,
                       brand VARCHAR, price DECIMAL(8,2));
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, store_id INTEGER,
                     order_date DATE, status VARCHAR, channel VARCHAR);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER,
                          unit_price DECIMAL(8,2), discount DECIMAL(4,2));
"""
DESCRIPTIONS = {
    "stores": "physical stores; channel 'online' orders still carry the fulfilling store",
    "customers": "one row per customer; segment is new, regular or loyal",
    "products": "catalog; price is the list price in dollars",
    "orders": "status is completed, returned or cancelled; channel is store or online",
    "order_items": "lines of an order; revenue of a line is quantity * unit_price * (1 - discount)",
}
BLOCKED_COLUMNS = {"email", "phone"}  # personal data the analyst tool must never return


def build(path: str | Path, seed: int = 11) -> None:
    """Create the database file from scratch. Same seed, same data."""
    path = Path(path)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    con.execute("BEGIN")  # one transaction: much faster than a commit per row
    stores = [(i + 1, CITIES[s], s, rng.randint(2005, 2022))
              for i, s in enumerate(STATES + ["IN", "IL"])]
    con.executemany("INSERT INTO stores VALUES (?, ?, ?, ?)", stores)
    start = dt.date(2025, 1, 1)
    customers = []
    for i in range(1, 301):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        customers.append((i, name, f"user{i}@mail.example", f"574-555-{1000 + i}",
                          rng.choice(STATES), start - dt.timedelta(days=rng.randint(0, 900)),
                          rng.choices(SEGMENTS, [3, 5, 2])[0]))
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)
    products = []
    for i in range(1, 61):
        category = list(CATEGORIES)[i % len(CATEGORIES)]
        lo, hi = CATEGORIES[category]
        brand = rng.choice(BRANDS)
        products.append((i, f"{brand} {category[:-1] if category.endswith('s') else category} "
                            f"{i}", category, brand, round(rng.uniform(lo, hi), 2)))
    con.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)
    orders, items = [], []
    for oid in range(1, 2001):
        date = start + dt.timedelta(days=rng.randint(0, 364))
        orders.append((oid, rng.randint(1, 300), rng.randint(1, len(stores)), date,
                       rng.choices(["completed", "returned", "cancelled"], [86, 9, 5])[0],
                       rng.choices(["store", "online"], [6, 4])[0]))
        for pid in rng.sample(range(1, 61), rng.randint(1, 4)):
            items.append((oid, pid, rng.randint(1, 3), float(products[pid - 1][4]),
                          rng.choice([0, 0, 0, 0.1, 0.2])))
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    con.execute("COMMIT")
    con.close()


def connect(path: str | Path) -> duckdb.DuckDBPyConnection:
    """Read-only connection with file and network access switched off in the engine."""
    return duckdb.connect(str(path), read_only=True,
                          config={"enable_external_access": "false"})


def schema(con: duckdb.DuckDBPyConnection) -> dict[str, list[tuple[str, str]]]:
    rows = con.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position").fetchall()
    out: dict[str, list[tuple[str, str]]] = {}
    for table, column, dtype in rows:
        out.setdefault(table, []).append((column, dtype))
    return out


def schema_text(con: duckdb.DuckDBPyConnection, tables: list[str] | None = None) -> str:
    """The schema as shown to a model. Blocked columns are left out entirely."""
    lines = []
    for table, columns in schema(con).items():
        if tables is not None and table not in tables:
            continue
        cols = ", ".join(f"{c} {t}" for c, t in columns if c not in BLOCKED_COLUMNS)
        lines.append(f"{table}({cols})  -- {DESCRIPTIONS.get(table, '')}")
    return "\n".join(lines)

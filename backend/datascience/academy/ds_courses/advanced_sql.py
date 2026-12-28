"""Course 15: Advanced SQL.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_WINDOW = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer TEXT, amount INTEGER)")
conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [
    (1, "ann", 1500), (2, "ann", 1500), (3, "bo", 4000), (4, "ann", 2500),
    (5, "bo", 4000), (6, None, 999), (7, "cy", 500), (8, "bo", 1200)])

print("GROUP BY collapses:", conn.execute(
    "SELECT customer, SUM(amount) FROM orders GROUP BY customer ORDER BY customer").fetchall())
print("a window keeps every row:")
for row in conn.execute("""
        SELECT order_id, customer, amount,
               SUM(amount) OVER (PARTITION BY customer) AS customer_total,
               ROUND(100.0 * amount / SUM(amount) OVER (PARTITION BY customer), 1) AS pct_of_customer
        FROM orders ORDER BY order_id"""):
    print("  ", row)

# The same customer totals with a self-join: correct, but the table is read twice
self_join = conn.execute("""
    SELECT o.order_id, t.total FROM orders AS o
    JOIN (SELECT customer, SUM(amount) AS total FROM orders GROUP BY customer) AS t
      ON t.customer = o.customer ORDER BY o.order_id""").fetchall()
print("self-join rows:", len(self_join), "(the NULL customer's order is lost: NULL = NULL is not true)")

# Grouped first, then a window over the groups: each customer's share of all revenue
print(conn.execute("""SELECT customer, SUM(amount),
                             ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1)
                      FROM orders GROUP BY customer ORDER BY 2 DESC""").fetchall())
'''

_CODE_RANKING = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE scores (player TEXT, score INTEGER)")
conn.executemany("INSERT INTO scores VALUES (?, ?)",
                 [("ana", 95), ("ben", 90), ("cai", 90), ("dee", 85), ("eli", 80)])
print("player score row_number rank dense_rank percent_rank cume_dist")
for row in conn.execute("""
        SELECT player, score,
               ROW_NUMBER() OVER (ORDER BY score DESC, player),   -- a tie-breaker makes it deterministic
               RANK()         OVER w,
               DENSE_RANK()   OVER w,
               PERCENT_RANK() OVER w,
               CUME_DIST()    OVER w
        FROM scores WINDOW w AS (ORDER BY score DESC)
        ORDER BY score DESC, player"""):
    print(*row)

ranked = """SELECT ROW_NUMBER() OVER (ORDER BY score DESC, player) AS n,
                   RANK() OVER (ORDER BY score DESC) AS r, DENSE_RANK() OVER (ORDER BY score DESC) AS d
            FROM scores"""
for top in (2, 3):
    kept = [conn.execute(f"SELECT COUNT(*) FROM ({ranked}) WHERE {c} <= ?", (top,)).fetchone()[0] for c in "nrd"]
    print(f"top {top}: ROW_NUMBER keeps {kept[0]}, RANK keeps {kept[1]}, DENSE_RANK keeps {kept[2]} players")
'''

_CODE_RUNNING = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, day TEXT, amount INTEGER)")
conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [
    (1, "2024-01-01", 1500), (2, "2024-01-01", 1500), (3, "2024-01-02", 4000),
    (4, "2024-01-04", 2500), (5, "2024-01-04", 4000), (6, "2024-01-04", 999)])
print("order day        amount RANGE(default) ROWS  no ORDER BY  LAST_VALUE(default)  LAST_VALUE(full)")
for row in conn.execute("""
        SELECT order_id, day, amount,
               SUM(amount) OVER (ORDER BY day),
               SUM(amount) OVER (ORDER BY day, order_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
               SUM(amount) OVER (),
               LAST_VALUE(order_id) OVER (ORDER BY day, order_id),
               LAST_VALUE(order_id) OVER (ORDER BY day, order_id
                                          ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
        FROM orders ORDER BY order_id"""):
    print(*row)

# A 3-row moving average of daily revenue: the first rows average over fewer rows
for row in conn.execute("""
        WITH daily AS (SELECT day, SUM(amount) AS revenue FROM orders GROUP BY day)
        SELECT day, revenue,
               ROUND(AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2),
               COUNT(*) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
        FROM daily"""):
    print("daily:", row)
'''

_CODE_RECURSION = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE links (src TEXT, dst TEXT)")
conn.executemany("INSERT INTO links VALUES (?, ?)", [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])

# UNION (not UNION ALL) discards rows already produced, so a cycle stops when rows repeat exactly
reach = conn.execute("""WITH RECURSIVE r(node) AS (
                            SELECT 'a' UNION SELECT l.dst FROM links AS l JOIN r ON l.src = r.node)
                        SELECT node FROM r ORDER BY node""").fetchall()
print("reachable from a, with UNION:", [n for (n,) in reach])

# Once a depth column is added, rows never repeat: UNION no longer helps, a depth limit does
deep = conn.execute("""WITH RECURSIVE r(node, depth) AS (
                           SELECT 'a', 0 UNION SELECT l.dst, r.depth + 1 FROM links AS l JOIN r ON l.src = r.node
                           WHERE r.depth < 7)
                       SELECT COUNT(*), MAX(depth) FROM r""").fetchone()
print("with a depth column and a limit of 7: rows, max depth =", deep)

# A path guard visits each node once per path and needs no arbitrary limit
paths = conn.execute("""WITH RECURSIVE r(node, depth, path) AS (
                            SELECT 'a', 0, '/a/'
                            UNION ALL
                            SELECT l.dst, r.depth + 1, r.path || l.dst || '/' FROM links AS l JOIN r ON l.src = r.node
                            WHERE instr(r.path, '/' || l.dst || '/') = 0)
                        SELECT node, depth, path FROM r ORDER BY depth""").fetchall()
print("with a path guard:", paths)

# Recursion also generates rows: the 1st of every month of 2024
months = conn.execute("""WITH RECURSIVE m(d) AS (SELECT '2024-01-01' UNION ALL
                             SELECT date(d, '+1 month') FROM m WHERE d < '2024-12-01') SELECT d FROM m""").fetchall()
print(len(months), "months:", months[0][0], "...", months[-1][0])
'''

_CODE_PLANS = '''import sqlite3

import numpy as np

rng = np.random.default_rng(5)
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER)")
customers = np.where(rng.random(20_000) < 0.1, 1, rng.integers(2, 1_001, 20_000))   # customer 1: about 10%
conn.executemany("INSERT INTO orders (customer_id, amount) VALUES (?, ?)",
                 [(int(c), int(a)) for c, a in zip(customers, rng.integers(500, 20_000, 20_000))])

def plan(sql):
    """EXPLAIN QUERY PLAN as indented lines (two spaces per level)."""
    level, lines = {0: -1}, []
    for node, parent, _, detail in conn.execute("EXPLAIN QUERY PLAN " + sql):
        level[node] = level[parent] + 1
        lines.append("  " * level[node] + detail)
    return lines

query = "SELECT SUM(amount) FROM orders WHERE customer_id = 1"
print("before the index:", plan(query))
conn.execute("CREATE INDEX orders_customer ON orders(customer_id)")
print("after the index: ", plan(query))
print("correlated subquery:", plan("""SELECT COUNT(*) FROM orders AS o WHERE o.amount >
    (SELECT AVG(p.amount) FROM orders AS p WHERE p.customer_id = o.customer_id)"""))

conn.execute("ANALYZE")                                  # statistics for the planner
stat = conn.execute("SELECT stat FROM sqlite_stat1 WHERE idx = 'orders_customer'").fetchone()[0]
actual = dict(conn.execute("SELECT customer_id, COUNT(*) FROM orders WHERE customer_id IN (1, 2) GROUP BY 1"))
print(f"sqlite_stat1 says '{stat}': the planner expects {stat.split()[1]} rows for any customer")
print(f"actual rows: customer 1 has {actual[1]:,}, customer 2 has {actual[2]}")
'''

_CODE_INDEXES = '''import datetime as dt
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, amount INTEGER)")
days = [(dt.date(2024, 1, 1) + dt.timedelta(days=d)).isoformat() for d in range(366)]
conn.executemany("INSERT INTO orders (customer_id, day, amount) VALUES (?, ?, ?)",
                 [(i % 500, days[i * 7 % 366], i % 997) for i in range(30_000)])

def run(label, sql, params):
    """Print the plan, the virtual-machine instructions executed and the result of one query."""
    count = 0
    def tick():
        nonlocal count
        count += 1
        return 0                                         # non-zero would abort the query
    conn.set_progress_handler(tick, 1)
    result = conn.execute(sql, params).fetchone()[0]
    conn.set_progress_handler(None, 1)
    detail = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
    print(f"{label:36} {count:>6,} steps  sum {result}  {detail}")

by_customer = "SELECT SUM(amount) FROM orders WHERE customer_id = ? AND day >= ?"
by_day = "SELECT SUM(amount) FROM orders WHERE day = ?"
run("no index: customer + day", by_customer, (42, "2024-07-01"))
conn.execute("CREATE INDEX orders_customer_day ON orders(customer_id, day)")
run("(customer_id, day): customer + day", by_customer, (42, "2024-07-01"))
run("(customer_id, day): day only", by_day, ("2024-07-01",))
conn.execute("CREATE INDEX orders_day ON orders(day)")
run("(day) added: day only", by_day, ("2024-07-01",))
conn.execute("CREATE INDEX orders_cda ON orders(customer_id, day, amount)")
run("(customer_id, day, amount): covering", by_customer, (42, "2024-07-01"))
'''

_CODE_JOINS = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.executescript("""
    CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, region TEXT);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER);
    CREATE TABLE orders_text (order_id INTEGER PRIMARY KEY, customer_ref TEXT, amount INTEGER);  -- 42 stored as '0042'
    CREATE INDEX orders_customer ON orders(customer_id);
    CREATE INDEX orders_text_ref ON orders_text(customer_ref);""")
conn.executemany("INSERT INTO customers VALUES (?, ?)", [(i, "NSEW"[i % 4]) for i in range(1, 501)])
conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(i, i % 500 + 1, i % 997) for i in range(1, 5001)])
conn.executemany("INSERT INTO orders_text VALUES (?, ?, ?)", [(i, f"{i % 500 + 1:04d}", i % 997) for i in range(1, 5001)])

def steps(sql):                                          # result and virtual-machine instructions
    count = 0
    def tick():
        nonlocal count
        count += 1
        return 0
    conn.set_progress_handler(tick, 1)
    result = conn.execute(sql).fetchone()[0]
    conn.set_progress_handler(None, 1)
    return result, count

for table, key in (("orders", "customer_id"), ("orders_text", "customer_ref")):
    sql = f"SELECT COUNT(*) FROM customers AS c JOIN {table} AS o ON o.{key} = c.customer_id WHERE c.region = 'N'"
    result, count = steps(sql)
    plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
    print(f"join on {key}: {result} orders, {count:,} steps, plan {plan}")
for literal in ("42", "'0042'"):
    found = conn.execute(f"SELECT COUNT(*) FROM orders_text WHERE customer_ref = {literal}").fetchone()[0]
    print(f"WHERE customer_ref = {literal}: {found} rows")
'''

_CODE_PATTERNS = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE clicks (user_id INTEGER, ts TEXT)")
conn.executemany("INSERT INTO clicks VALUES (?, ?)", [
    (1, "2024-03-01 09:00:00"), (1, "2024-03-01 09:10:00"), (1, "2024-03-01 09:55:00"),
    (1, "2024-03-01 10:20:00"), (1, "2024-03-01 11:30:00"),
    (1, "2024-03-02 08:00:00"), (1, "2024-03-04 08:00:00"), (1, "2024-03-05 08:00:00")])

sessions = conn.execute("""
    WITH c AS (SELECT user_id, ts, CAST(strftime('%s', ts) AS INTEGER) AS t FROM clicks),
    flagged AS (SELECT user_id, ts, t, CASE WHEN t - LAG(t) OVER (PARTITION BY user_id ORDER BY t) <= 1800
                                            THEN 0 ELSE 1 END AS new_session FROM c)
    SELECT ts, SUM(new_session) OVER (PARTITION BY user_id ORDER BY t ROWS UNBOUNDED PRECEDING) AS session,
           strftime('%H', ts) AS clock_hour
    FROM flagged ORDER BY t""").fetchall()
for row in sessions[:5]:
    print("session", row)

islands = conn.execute("""
    WITH days AS (SELECT DISTINCT user_id, date(ts) AS day FROM clicks),
    numbered AS (SELECT user_id, day,
                        julianday(day) - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day) AS grp FROM days)
    SELECT MIN(day), MAX(day), COUNT(*) FROM numbered GROUP BY user_id, grp ORDER BY MIN(day)""").fetchall()
print("islands of consecutive active days:", islands)

pivot = conn.execute("""SELECT SUM(CASE WHEN date(ts) = '2024-03-01' THEN 1 ELSE 0 END) AS mar_1,
                               SUM(CASE WHEN date(ts) > '2024-03-01' THEN 1 ELSE 0 END) AS later
                        FROM clicks""").fetchone()
print("pivot by CASE, clicks on 1 March and later:", pivot)
'''

_CODE_SPINE = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, ordered_at TEXT, amount INTEGER)")  # times in UTC
conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [
    (1, "2024-01-01 10:00:00", 1500), (2, "2024-01-01 15:00:00", 1500), (3, "2024-01-02 09:00:00", 4000),
    (4, "2024-01-04 11:00:00", 2500), (5, "2024-01-04 12:00:00", 4000), (6, "2024-01-04 23:30:00", 999),
    (7, "2024-01-06 08:00:00", 500), (8, "2024-01-06 13:00:00", 1200)])

rows = conn.execute("""
    WITH RECURSIVE spine(day) AS (
        SELECT '2024-01-01' UNION ALL SELECT date(day, '+1 day') FROM spine WHERE day < '2024-01-07')
    SELECT spine.day, COUNT(o.order_id) AS orders, COUNT(*) AS count_star, COALESCE(SUM(o.amount), 0) AS revenue
    FROM spine LEFT JOIN orders AS o ON o.ordered_at >= spine.day AND o.ordered_at < date(spine.day, '+1 day')
    GROUP BY spine.day ORDER BY spine.day""").fetchall()
for row in rows:
    print(row)
active = [r for r in rows if r[1] > 0]
print(f"mean orders per active day {sum(r[1] for r in active) / len(active):.2f}, "
      f"per calendar day {sum(r[1] for r in rows) / len(rows):.2f}")
print("total with COUNT(o.order_id):", sum(r[1] for r in rows), " with COUNT(*):", sum(r[2] for r in rows))

# The same orders by local day in a zone one hour ahead of UTC: order 6 moves to 5 January
local = conn.execute("""SELECT date(ordered_at, '+1 hour') AS local_day, COUNT(*) FROM orders
                        GROUP BY local_day ORDER BY local_day""").fetchall()
print("by UTC+1 day:", local)
'''

_CODE_COHORTS = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (customer TEXT, month TEXT)")
conn.executemany("INSERT INTO orders VALUES (?, ?)", [
    ("A", "2024-01"), ("A", "2024-02"), ("A", "2024-03"), ("A", "2024-04"), ("B", "2024-01"), ("B", "2024-03"),
    ("C", "2024-01"), ("D", "2024-02"), ("D", "2024-03"), ("E", "2024-02"), ("F", "2024-02"), ("F", "2024-04")])

COHORTS = """
    WITH o AS (SELECT DISTINCT customer, CAST(substr(month, 6, 2) AS INTEGER) AS m FROM orders WHERE month >= ?),
    firsts AS (SELECT customer, MIN(m) AS cohort FROM o GROUP BY customer),
    sizes AS (SELECT cohort, COUNT(*) AS size FROM firsts GROUP BY cohort),
    offsets(k) AS (SELECT 0 UNION ALL SELECT k + 1 FROM offsets WHERE k < 3)
    SELECT s.cohort, k.k, s.size, COUNT(o.customer) AS active, ROUND(1.0 * COUNT(o.customer) / s.size, 3)
    FROM sizes AS s JOIN offsets AS k ON s.cohort + k.k <= (SELECT MAX(m) FROM o)      -- observed months only
    LEFT JOIN firsts AS f ON f.cohort = s.cohort
    LEFT JOIN o ON o.customer = f.customer AND o.m = s.cohort + k.k
    GROUP BY s.cohort, k.k ORDER BY s.cohort, k.k"""

print("(cohort month, months since, size, active, retention) from the full history:")
for row in conn.execute(COHORTS, ("2024-01",)):
    print("  ", row)
print("the same query on orders from February only, so January's customers re-enter later cohorts:")
for row in conn.execute(COHORTS, ("2024-02",)):
    print("  ", row)
'''

_CODE_OPTIMISE = '''import sqlite3
import numpy as np

rng = np.random.default_rng(11)
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER)")
customer = [None if u < 0.02 else int(c) for u, c in zip(rng.random(1_000), rng.integers(1, 101, 1_000))]
conn.executemany("INSERT INTO orders (customer_id, amount) VALUES (?, ?)",
                 zip(customer, rng.integers(500, 20_000, 1_000).tolist()))

def measure(sql):                                        # (answer, virtual-machine instructions)
    count = 0
    def tick():
        nonlocal count
        count += 1
        return 0
    conn.set_progress_handler(tick, 1)
    answer = conn.execute(sql).fetchone()[0]
    conn.set_progress_handler(None, 1)
    return answer, count

CORRELATED = """SELECT COUNT(*) FROM orders AS o WHERE o.amount >
                (SELECT AVG(p.amount) FROM orders AS p WHERE p.customer_id = o.customer_id)"""
WINDOW = """SELECT COUNT(*) FROM (SELECT amount, AVG(amount) OVER (PARTITION BY customer_id) AS avg_amount
                                 FROM orders {}) WHERE amount > avg_amount"""
for label, sql in (("correlated, no index", CORRELATED), ("window", WINDOW.format("")),
                   ("window, known customers", WINDOW.format("WHERE customer_id IS NOT NULL")),
                   ("correlated, with an index", CORRELATED)):
    if label.endswith("an index"):                       # add the index before the last measurement
        conn.execute("CREATE INDEX IF NOT EXISTS orders_customer ON orders(customer_id)")
    answer, count = measure(sql)
    print(f"{label:26} answer {answer}  {count:>9,} instructions")
'''

_CODE_TESTING = '''import sqlite3

conn = sqlite3.connect(":memory:")
conn.executescript("""
    CREATE TABLE customers (customer_id INTEGER, region TEXT);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_at TEXT, amount INTEGER);
    INSERT INTO customers VALUES (1, 'North'), (2, 'South'), (2, 'South'), (3, 'East'), (4, 'West');
    INSERT INTO orders VALUES (1, 1, '2024-01-05 10:00:00', 1000), (2, 2, '2024-01-20 12:00:00', 2000),
                              (3, NULL, '2024-01-25 09:00:00', 500), (4, 3, '2024-01-31 18:30:00', 700),
                              (5, 1, '2024-03-02 08:00:00', 1500), (6, 2, '2024-03-15 16:00:00', 800);""")

# Each test is a query that must return no rows; any row it returns describes a failure
TESTS = {
    "customers has one row per customer_id":
        "SELECT customer_id, COUNT(*) FROM customers GROUP BY customer_id HAVING COUNT(*) > 1",
    "every order's customer exists":
        """SELECT order_id FROM orders AS o WHERE customer_id IS NOT NULL
           AND NOT EXISTS (SELECT 1 FROM customers AS c WHERE c.customer_id = o.customer_id)""",
    "every order has a customer":
        "SELECT order_id FROM orders WHERE customer_id IS NULL",
    "joined revenue reconciles with the orders table":
        """SELECT joined, total FROM (SELECT SUM(o.amount) AS joined FROM orders AS o JOIN customers USING (customer_id)),
                                     (SELECT SUM(amount) AS total FROM orders) WHERE joined IS NOT total""",
    "BETWEEN keeps every January order":
        """SELECT order_id FROM orders WHERE ordered_at >= '2024-01-01' AND ordered_at < '2024-02-01'
           EXCEPT SELECT order_id FROM orders WHERE ordered_at BETWEEN '2024-01-01' AND '2024-01-31'""",
}
for name, sql in TESTS.items():
    failures = conn.execute(sql).fetchall()
    print(f"{'PASS' if not failures else 'FAIL'}  {name}: {failures}")
'''

SPEC = {
    "number": 15,
    "id": "advanced-sql",
    "title": "Advanced SQL",
    "level": "Intermediate",
    "track": "Data engineering",
    "description": (
        "Analytical SQL is where data engineering and analysis meet: the same query must be correct at the "
        "declared grain and fast enough to run repeatedly. This course covers window functions, ranking and "
        "running totals, recursive CTEs, execution plans, indexing and join strategy, then applies them to "
        "date spines, cohorts and tested analytical queries."
    ),
    "prerequisites": [
        "SQL for Data Science or equivalent.",
        "Data Cleaning or equivalent.",
    ],
    "prerequisite_courses": ["sql-for-data-science", "data-cleaning"],
    "outcomes": [
        "Write window-function queries that rank, compare and accumulate values without collapsing rows",
        "Read an execution plan and use indexes and join strategy to remove a measured bottleneck",
        "Build date spines and cohort queries that keep zero-activity periods visible",
        "Test analytical SQL for grain, duplicates, nulls and boundary dates before trusting it",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Window functions",
            "definition": "A window function computes a value over a set of rows related to the current row without collapsing those rows into a single output, using PARTITION BY to define groups and ORDER BY to define sequence.",
            "application": "Ranking orders within each customer or comparing a transaction with the customer's average uses a window rather than a self-join.",
            "pitfall": "Adding a window function in the same SELECT as GROUP BY mixes two levels of aggregation unless the window is applied after grouping in a subquery.",
            "objectives": [
                "Predict which rows a PARTITION BY window contains for any row, including the single partition that collects NULL keys, as partition_aggregate does in Step 1 of the build.",
                "Place window functions in SQL's logical evaluation order and explain why they cannot appear in WHERE, GROUP BY or HAVING.",
                "Combine GROUP BY with a window over the grouped rows, such as SUM(SUM(x)) OVER (), to compute shares of a total in one query.",
            ],
            "sections": [
                {
                    "title": "What the window sees",
                    "body": (
                        "For every row of the result, a window function looks at a set of related rows and returns one value computed from them. The OVER clause describes that set. PARTITION BY splits the rows into groups by one or more expressions, and unless an ORDER BY narrows it further, the window of a row is every row of its own partition. With an empty OVER () the whole result is one partition."
                        "\n\n"
                        "For a row r with partition key k(r), an aggregate window computes"
                        "\n\n"
                        "    f(r) = agg { x(s) : s ∈ input rows, k(s) = k(r) }"
                        "\n\n"
                        "and attaches f(r) to r. Nothing is removed: if the input has 40,000 rows, the output has 40,000 rows, and all rows of one partition receive the same value. One row per key is what GROUP BY would have returned instead."
                        "\n\n"
                        "Three consequences follow. A window can be combined with the ordinary columns of the same row, so an order is compared with its customer's average in one expression, amount − AVG(amount) OVER (PARTITION BY customer_id). Different window functions in one SELECT can use different partitions, such as a customer total next to a regional total. And an ORDER BY inside OVER orders rows only within each partition: it does not sort the output, which still needs its own ORDER BY."
                    ),
                },
                {
                    "title": "Where windows run in a query",
                    "body": (
                        "SQL is written in one order and evaluated in another. The logical order of a SELECT statement is:"
                        "\n\n"
                        "1. FROM and JOIN build the input rows."
                        "\n"
                        "2. WHERE filters them."
                        "\n"
                        "3. GROUP BY forms groups, and HAVING filters the groups."
                        "\n"
                        "4. Window functions are computed."
                        "\n"
                        "5. The SELECT list is evaluated, then DISTINCT."
                        "\n"
                        "6. ORDER BY sorts, and LIMIT cuts."
                        "\n\n"
                        "The position of step 4 explains most window errors. A window cannot appear in WHERE, GROUP BY or HAVING, because those clauses run before windows exist; SQLite rejects such a query with the message 'misuse of window function'. A window sees only the rows that survived WHERE, so filtering to the last days of a month before computing a share of the month gives a share of those days: Step 3 of the build reports 29 March as 29.2% of March instead of 92.6% when the filter runs first. And in a grouped query the window runs over the groups, which is why its argument must then be an aggregate or a grouping column."
                        "\n\n"
                        "The practical rule: compute windows in a subquery or a common table expression over exactly the rows they must see, then filter, rank or join in the outer query."
                    ),
                },
                {
                    "title": "NULL keys, NULL values and named windows",
                    "body": (
                        "PARTITION BY treats NULL keys the way GROUP BY does: all rows whose key is NULL form one partition. In the build's shop, the 424 guest orders without a customer_id become one extra partition, so 1,756 customers give 1,757 partitions. Whether that is right depends on the question; usually guest orders should be filtered out or labelled explicitly rather than averaged together as if they were one customer."
                        "\n\n"
                        "Aggregate windows ignore NULL values, as ordinary aggregates do. SUM and AVG skip them, COUNT(x) counts only non-NULL values while COUNT(*) counts rows, and a partition containing nothing but NULLs gives NULL rather than 0. Your partition_aggregate in Step 1 implements exactly these rules, and it matches SQLite on all 40,000 orders."
                        "\n\n"
                        "When several functions share a window, define it once in a WINDOW clause, written after WHERE, GROUP BY and HAVING, and refer to it by name:"
                        "\n\n"
                        "    SELECT order_id, COUNT(*) OVER w, AVG(amount_pence) OVER w FROM orders WINDOW w AS (PARTITION BY customer_id)"
                        "\n\n"
                        "SQLite added window functions in version 3.25.0 (2018). Python's sqlite3.sqlite_version tells you which SQLite your interpreter uses, and the build notebook prints it in its first cell."
                    ),
                },
                {
                    "title": "Cost and the alternatives",
                    "body": (
                        "A window over partitions needs the rows of each partition together and, within a partition, in the window's ORDER BY. SQLite achieves this by sorting the input on the partition and ordering keys, which appears in a query plan as USE TEMP B-TREE FOR ORDER BY, and then makes one pass over the sorted rows. The cost is dominated by the sort, about n log₂ n comparisons for n rows, followed by linear work. If an index already delivers the rows in partition order, the sort can disappear."
                        "\n\n"
                        "The traditional alternative is a self-join: aggregate the table by key in a subquery and join the result back to every row. It gives the same totals but reads the table twice, and it has a trap the window does not: the join condition t.key = o.key is never true when the key is NULL, so rows with a NULL key silently disappear from the result. The code below shows both."
                        "\n\n"
                        "The most expensive alternative is a correlated subquery that recomputes the aggregate for every row. Its plan contains a CORRELATED SCALAR SUBQUERY, and without an index it re-reads the whole table once per row; Step 8 of the build measures it against the window function on the shop."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: comparing each order with its customer",
                "body": (
                    "The tiny shop in the build has eight orders, and customer 2 placed three of them: 4,000, 4,000 and 1,200 pence. The question 'how does each order compare with this customer's usual order?' needs, on every order row, a value computed from all three rows."
                    "\n\n"
                    "A window SUM(amount) OVER (PARTITION BY customer) attaches 9,200 to each of customer 2's rows, and AVG attaches 9,200 / 3 = 3,066.67. The deviations from the average are 4,000 − 3,066.67 = +933.33 for each of the two large orders and 1,200 − 3,066.67 = −1,866.67 for the small one; deviations from a mean always add up to zero, and these do, up to rounding. As shares of the customer's total the three orders are 43.5%, 43.5% and 13.0%."
                    "\n\n"
                    "GROUP BY customer would instead have returned one row for customer 2, with the total 9,200, and the order-level detail would be gone. On the whole tiny shop the window query returns 8 rows and the GROUP BY query 4: one for each of the three customers with orders and one for the guest order with a NULL customer. Both are correct answers, to different questions."
                ),
            },
            "code": {
                "title": "Window, GROUP BY and self-join on the same orders",
                "source": _CODE_WINDOW,
                "explanation": "GROUP BY returns 4 rows, including the NULL group with 999. The window keeps all 8 orders: ann's three orders all carry the customer total of 5,500, of which order 4 is 45.5%. The self-join returns only 7 rows, because the guest order's NULL key never satisfies the join condition. The last query groups first and then runs a window over the groups: bo's 9,200 is 56.8% of all revenue and the guest group's 999 is 6.2%.",
            },
            "practice": [
                "In Step 1 of the build notebook, run partition_aggregate on the shop's customer_id and amount_pence columns with min, and check the result against MIN(amount_pence) OVER (PARTITION BY customer_id).",
                "Rewrite customer_comparison from Step 1 without a window, using a grouped subquery joined back to orders, and compare the row counts of both versions when the WHERE customer_id IS NOT NULL filter is removed.",
                "Write one query that returns each region's revenue, its share of the total and the region's rank by revenue, using GROUP BY and two windows over the grouped rows.",
                "Explain why SELECT order_id, amount_pence, SUM(amount_pence) OVER () FROM orders WHERE day = '2024-03-31' does not give each order's share of March revenue, and fix the query.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Ranking",
            "definition": "ROW_NUMBER, RANK and DENSE_RANK assign positions within a window, differing in how they treat ties: row numbers are unique, rank leaves gaps, and dense rank does not.",
            "application": "Selecting each customer's most recent order uses ROW_NUMBER partitioned by customer and ordered by order date descending, filtered in an outer query.",
            "pitfall": "Filtering on a window alias in the same WHERE clause fails because window functions are evaluated after WHERE, so the rank must be computed in a subquery or CTE.",
            "objectives": [
                "Compute ROW_NUMBER, RANK and DENSE_RANK by hand for a list with ties, and express each as a count of the rows before the current one, as rank_values does in Step 2 of the build.",
                "Write a deterministic top-N-per-group query with a unique tie-breaker, ranking in a subquery and filtering outside it.",
                "Choose between ROW_NUMBER, RANK and DENSE_RANK for a stated rule about ties, and compute NTILE, PERCENT_RANK and CUME_DIST.",
            ],
            "sections": [
                {
                    "title": "Three ways to number rows",
                    "body": (
                        "Within a partition sorted by the window's ORDER BY, let the rows be r_1, r_2, ..., r_n and let v(r) be a row's ordering value. The three functions differ only in what they count:"
                        "\n\n"
                        "    ROW_NUMBER(r_i) = i"
                        "\n"
                        "    RANK(r) = 1 + (number of rows whose value comes strictly before v(r))"
                        "\n"
                        "    DENSE_RANK(r) = 1 + (number of distinct values that come strictly before v(r))"
                        "\n\n"
                        "Without ties all three agree. With a tie, ROW_NUMBER still numbers consecutively, RANK gives the tied rows the same value and then jumps by the size of the tie, and DENSE_RANK gives the same value without jumping. For the scores 95, 90, 90, 85 in descending order the results are 1, 2, 3, 4 and 1, 2, 2, 4 and 1, 2, 2, 3. The largest RANK in a partition of n rows is at most n, and the largest DENSE_RANK equals the number of distinct values."
                        "\n\n"
                        "The definitions also give the algorithm that your rank_values implements in Step 2: sort the positions by value, walk through them, and whenever the value changes start a new RANK, equal to the current position, and a new DENSE_RANK, one more than the previous one."
                    ),
                },
                {
                    "title": "Ties and determinism",
                    "body": (
                        "ROW_NUMBER is the only one of the three that must break ties, and SQL does not say how. Two orders of the same customer with the same amount can be numbered 1 and 2 today and 2 and 1 tomorrow, after a new index or a different plan, and a report that keeps 'the' largest order then changes although the data did not. The cure is a unique ORDER BY: add a tie-breaker that identifies the row, usually the primary key, as in ORDER BY amount_pence DESC, order_id."
                        "\n\n"
                        "Ties are common in real data. Among the 39,576 orders of known customers in the build's shop, 538 tie with an earlier order of the same customer at the same amount, and these are exactly the rows where RANK and ROW_NUMBER differ. Rounded prices, dates without times and integer scores all create ties."
                        "\n\n"
                        "In Python, a stable sort, which keeps equal elements in their input order, provides the tie-breaker for a model of ROW_NUMBER: if the rows arrive in order_id order, a stable sort by amount descending reproduces ORDER BY amount DESC, order_id. Step 2 uses this to check your rank_values against SQLite on every order of the shop, for all three functions."
                    ),
                },
                {
                    "title": "Top-N per group and its variants",
                    "body": (
                        "Most uses of ranking reduce to keeping the first rows of each partition. The rank is computed in a subquery and filtered outside it, and the choice of function encodes the rule for ties:"
                        "\n\n"
                        "- ROW_NUMBER ≤ N keeps exactly N rows per group, such as the three largest orders, with ties settled by the tie-breaker."
                        "\n"
                        "- RANK ≤ N keeps every row that has fewer than N rows strictly ahead of it, so a tie at the boundary returns more than N rows."
                        "\n"
                        "- DENSE_RANK ≤ N keeps every row whose value is among the N largest distinct values, possibly many more than N rows."
                        "\n\n"
                        "Deduplication is the same pattern with N = 1: to keep the latest version of each record in a table that receives repeated loads, rank by load time descending within each key and keep row number 1. The cost is one sort of the table by key and ordering value, followed by a single filtering pass."
                        "\n\n"
                        "For one group, ORDER BY ... LIMIT N is simpler and can use an index to stop early. The window version exists for the 'per group' questions, where LIMIT cannot help because it applies to the whole result."
                    ),
                },
                {
                    "title": "Relative positions: NTILE, PERCENT_RANK and CUME_DIST",
                    "body": (
                        "Three more functions place rows on a relative scale. NTILE(b) deals the n ordered rows into b buckets numbered 1 to b whose sizes differ by at most one, larger buckets first: with n = 10 and b = 4 the bucket sizes are 3, 3, 2 and 2. PERCENT_RANK is"
                        "\n\n"
                        "    PERCENT_RANK = (RANK − 1) / (n − 1)"
                        "\n\n"
                        "which runs from 0 for the first row to 1 for the last, and is 0 in a partition of one row. CUME_DIST is the fraction of the partition's rows that come before the current row or tie with it, so it is never 0 and always ends at 1."
                        "\n\n"
                        "These functions label rows, such as top-decile customers, and compare positions across groups of different sizes. They follow the tie rules of RANK, with one exception: tied rows always share a PERCENT_RANK and a CUME_DIST, but NTILE works by position and can put two tied rows into different buckets. The exercises at the end of the build notebook reimplement NTILE and PERCENT_RANK in Python and check both against SQLite."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a leaderboard with a tie",
                "body": (
                    "Five players, ana, ben, cai, dee and eli, scored 95, 90, 90, 85 and 80, and a prize goes to 'the top two'. Ranking by score descending, with the player's name as the tie-breaker for ROW_NUMBER, gives:"
                    "\n\n"
                    "- ROW_NUMBER: 1, 2, 3, 4, 5"
                    "\n"
                    "- RANK: 1, 2, 2, 4, 5"
                    "\n"
                    "- DENSE_RANK: 1, 2, 2, 3, 4"
                    "\n\n"
                    "Keeping 'rank at most 2' keeps 2 players with ROW_NUMBER (ana and ben; cai loses the tie only because of the alphabet), 3 with RANK and 3 with DENSE_RANK. Keeping 'at most 3' keeps 3, 3 and 4 players: DENSE_RANK now also admits dee, because 85 is the third distinct score."
                    "\n\n"
                    "The percent ranks are (RANK − 1)/(5 − 1): 0, 0.25, 0.25, 0.75 and 1.0. The cumulative distribution counts the players at or ahead of each score: 0.2, 0.6, 0.6, 0.8 and 1.0. Which numbering is right is a business decision rather than a technical one. If two prizes exist and a tie must be shared, RANK expresses that rule, while ROW_NUMBER hides the tie."
                ),
            },
            "code": {
                "title": "ROW_NUMBER, RANK, DENSE_RANK and relative positions in SQLite",
                "source": _CODE_RANKING,
                "explanation": "The output reproduces the worked example. ben and cai tie on 90: ROW_NUMBER gives them 2 and 3 because the name breaks the tie, RANK and DENSE_RANK give both 2, and dee then gets RANK 4 but DENSE_RANK 3. Both tied players have PERCENT_RANK 0.25 and CUME_DIST 0.6. For the top 2, ROW_NUMBER keeps 2 players and the other two functions keep 3; for the top 3, DENSE_RANK keeps 4.",
            },
            "practice": [
                "In Step 2 of the build notebook, predict the output of rank_values on [5, 3, 5, 5, 1] for each method and both directions before running it, then check your predictions.",
                "Change top_n_per_customer from Step 2 to use RANK and find, on the shop, the smallest n for which it returns more rows than the ROW_NUMBER version.",
                "Create a table orders_loads with the tiny shop's order columns plus loaded_at and no primary key, insert every order twice with two different load times, then write a query that keeps only the latest version of each order_id and check that it returns 8 rows.",
                "Use NTILE(10) to label each customer of the shop by total revenue, and report the share of all revenue that comes from the top decile.",
            ],
            "build_step": 2,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Running totals",
            "definition": "A running total is a cumulative aggregate computed with SUM over an ORDER BY window whose default frame includes all rows from the partition start through the current row.",
            "application": "Cumulative revenue by day, along with the share of the month's total reached so far, is computed with SUM over PARTITION BY month ORDER BY day.",
            "pitfall": "An ORDER BY without an explicit ROWS or RANGE frame yields a cumulative result, while omitting ORDER BY yields the partition total, so the intended frame must be stated.",
            "objectives": [
                "State the default window frame with and without ORDER BY, and predict the running total of tied rows under RANGE and ROWS frames, as running_total does in Step 3 of the build.",
                "Write a moving average with ROWS BETWEEN k PRECEDING AND CURRENT ROW and explain what the first k rows of a partition receive.",
                "Compute month-to-date totals and shares by combining a running window with a partition total over the same partition.",
            ],
            "sections": [
                {
                    "title": "Frames: which rows count as 'so far'",
                    "body": (
                        "Once a window has an ORDER BY, each row's aggregate is computed over a frame: a contiguous slice of its partition, defined relative to the current row. The general form is"
                        "\n\n"
                        "    ROWS or RANGE BETWEEN start AND end"
                        "\n\n"
                        "where start and end are each one of UNBOUNDED PRECEDING, k PRECEDING, CURRENT ROW, k FOLLOWING and UNBOUNDED FOLLOWING. ROWS counts physical rows: 2 PRECEDING means the two rows immediately before the current one in the window's order. RANGE works with ordering values instead, and in a RANGE frame CURRENT ROW means 'up to the last row whose ordering value equals this row's', the current row's last peer."
                        "\n\n"
                        "Two defaults apply when no frame is written. With an ORDER BY, the frame is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW: a running aggregate in which peers share one value. Without an ORDER BY, the frame is the whole partition. The change from a total to a running total is therefore caused by the ORDER BY alone, which surprises anyone who added it only to make the output look tidy."
                        "\n\n"
                        "Writing the frame out costs a few words and removes the ambiguity for every later reader. The build uses only ROWS frames with numeric offsets, which every SQLite version with window functions supports."
                    ),
                },
                {
                    "title": "Running totals, peers and LAST_VALUE",
                    "body": (
                        "With the rows of a partition sorted by ordering value, o_1 ≤ o_2 ≤ ... ≤ o_n, and amounts a_j, the two running sums are"
                        "\n\n"
                        "    ROWS:  T_i = a_1 + a_2 + ... + a_i"
                        "\n"
                        "    RANGE: T_i = sum of a_j over every j with o_j ≤ o_i"
                        "\n\n"
                        "They differ only inside a group of tied ordering values, where RANGE gives every member the total at the group's last row. Ordering orders by day alone, every order of a day gets the end-of-day total under RANGE; ordering by day and order_id makes every row unique, and the two frames agree. Step 3 of the build checks both frames on the 652 January orders of the shop."
                        "\n\n"
                        "The default frame also explains a classic surprise with LAST_VALUE. Because the default frame ends at the current row or its last peer, LAST_VALUE(x) OVER (ORDER BY t) returns the current row's own value, not the last value of the partition. The fix is an explicit frame that runs to UNBOUNDED FOLLOWING. FIRST_VALUE has no such problem, because every default frame starts at the beginning of the partition."
                        "\n\n"
                        "Running totals are cheap once the rows are sorted: one pass that adds each amount to an accumulator, so their cost is that of the sort."
                    ),
                },
                {
                    "title": "Moving averages and partial windows",
                    "body": (
                        "A trailing moving average over k + 1 rows uses the frame ROWS BETWEEN k PRECEDING AND CURRENT ROW:"
                        "\n\n"
                        "    MA_i = (x_(i−k) + x_(i−k+1) + ... + x_i) / (k + 1)"
                        "\n\n"
                        "At the start of a partition fewer than k rows precede the current one, and SQL does not return NULL there: it averages whatever the frame holds. The first value of a 7-day average is a single day's value and the second a two-day mean, so the first values average fewer rows and are noisier than the rest, although a chart presents them as the same 7-day average. If only complete windows should be reported, compute COUNT(*) over the same frame and keep the rows where it equals k + 1."
                        "\n\n"
                        "Two more cautions. A frame of k rows equals k days only if there is exactly one row per day: on daily data with missing days, 6 PRECEDING silently reaches back more than a week, so join the data to a date spine first (Step 4 of the build). And an average of averages is not an overall average: a 7-day mean of daily average order values weights a quiet day like a busy one. Your moving_average in Step 3 matches SQLite's AVG over a 7-row frame on all 366 days of the shop's daily revenue."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: month-to-date revenue at the end of March",
                "body": (
                    "In the build's shop, revenue on 29, 30 and 31 March 2024 was 251,317, 266,925 and 341,741 pence. The window SUM(revenue) OVER (PARTITION BY month ORDER BY day) gives month-to-date totals of 7,643,224, 7,910,149 and 8,251,890 pence. Dividing by SUM(revenue) OVER (PARTITION BY month), which is March's total of 8,251,890, gives 92.6%, 95.9% and 100.0%. On 1 April the partition changes, the running total restarts at 295,932 pence, and that is 2.9% of April."
                    "\n\n"
                    "Now filter to the five days from 29 March to 2 April in the same SELECT. WHERE runs before the windows, so March's partition holds only three days: the month-to-date totals become 251,317, 518,242 and 859,983, and 29 March appears to be 251,317 / 859,983 = 29.2% of March. Computing the windows in a CTE over all days and filtering in the outer query restores 92.6%."
                    "\n\n"
                    "The arithmetic is identical in both versions; only the set of rows each window sees has changed. Step 3 of the build prints both tables side by side."
                ),
            },
            "code": {
                "title": "RANGE and ROWS frames, LAST_VALUE and a moving average",
                "source": _CODE_RUNNING,
                "explanation": "Orders 1 and 2 share the day 1 January, so the default RANGE frame gives both 3,000, while ROWS gives 1,500 and 3,000. Without an ORDER BY every row gets the partition total, 14,499. LAST_VALUE with the default frame returns each row's own order_id, and 6 only with a frame that runs to UNBOUNDED FOLLOWING. The 3-row moving average of daily revenue starts with a single day, 3000.0, then averages two days, 3500.0, and three days, 4833.0, as the COUNT column shows.",
            },
            "practice": [
                "In Step 3 of the build notebook, call running_total on the January orders sorted by day only, and count how many rows differ between the RANGE and ROWS frames.",
                "Change the moving average in Step 3 so that it returns NULL until the frame holds seven rows, using COUNT(*) over the same frame, and count the days affected.",
                "Write a query that returns each order of customer 7 with the running number of the customer's orders and the days since the previous order, using LAG and julianday.",
                "Explain, with the tiny shop's orders, why LAST_VALUE(order_id) OVER (PARTITION BY day ORDER BY order_id) does not return each day's last order, and fix it.",
            ],
            "build_step": 3,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "CTEs and recursion",
            "definition": "A common table expression names a subquery for the duration of one statement with WITH, and a recursive CTE references itself through UNION ALL to walk a hierarchy or generate a sequence.",
            "application": "A recursive CTE traverses an employee reporting hierarchy, while a plain CTE breaks a long query into readable stages that each can be inspected.",
            "pitfall": "A recursive CTE with no termination condition or with a cycle in the data runs until the database's recursion or memory limit, so depth or path tracking is required.",
            "objectives": [
                "Structure a long query as a chain of named CTEs, each with a stated grain, and test each stage on its own.",
                "Trace the evaluation of a recursive CTE as a queue of anchor and recursive-step rows and say when it terminates, as org_chart_sql does in Step 4 of the build.",
                "Guard a recursive walk against cycles with a delimited path, and generate a sequence of dates that handles an empty range.",
            ],
            "sections": [
                {
                    "title": "Named stages",
                    "body": (
                        "A common table expression names a subquery for the duration of one statement. Its main value is structure rather than speed: a long analytical query becomes a sequence of named stages, each a small query that can be read, run and tested on its own."
                        "\n\n"
                        "    WITH firsts AS (...), activity AS (...), cohorts AS (...) SELECT ..."
                        "\n\n"
                        "Each CTE may use the CTEs defined before it, and the final SELECT may use any of them. Good stage names go with a stated grain, such as one row per customer or one row per customer and month, which makes join mistakes visible: joining a one-row-per-customer stage to a one-row-per-order stage returns one row per order, so each customer's attributes repeat once per order and must not be summed afterwards."
                        "\n\n"
                        "How a CTE is executed is the planner's decision. SQLite may fold a CTE into the main query like a subquery, or materialise it, computing it once into a temporary table, which the plan reports as MATERIALIZE. The cohort query in the integration section of the build has a plan that materialises three of its stages. Readability is the reason to write a CTE, and the plan, not the syntax, tells you what it costs."
                    ),
                },
                {
                    "title": "How a recursive CTE is evaluated",
                    "body": (
                        "A recursive CTE has an anchor and a recursive step joined by UNION ALL or UNION. SQLite evaluates it with a queue:"
                        "\n\n"
                        "1. Run the anchor and put its rows in the queue."
                        "\n"
                        "2. While the queue is not empty, take one row out, add it to the result, and run the recursive step with that row standing in for the CTE's own name."
                        "\n"
                        "3. Put the rows the step produces in the queue."
                        "\n\n"
                        "The recursion ends when the queue is empty, which happens only when the recursive step stops producing rows. A condition in the step, such as WHERE day < :end or WHERE depth < 10, is what stops a sequence or a walk. With UNION instead of UNION ALL, a row identical to one already produced is discarded, which ends some cycles, but only as long as rows can repeat exactly. As soon as each row carries a depth or a path, no two rows are identical and UNION no longer stops anything."
                        "\n\n"
                        "The anchor runs once, and the recursive step's condition does not filter it. That is why the date spine in Step 4 of the build puts its own condition on the anchor: without it, a range whose start lies after its end would still return the start day."
                    ),
                },
                {
                    "title": "Cycles, paths and limits",
                    "body": (
                        "Hierarchies stored as a parent column, such as manager_id or parent_category, are trees only by convention. One bad row, such as a chief executive whose manager is set to someone further down the chart, creates a cycle, and a walk down from any member of the cycle never ends. SQLite has no default limit on recursion, so the query runs until memory runs out. Step 4 of the build stops such a walk with a LIMIT after 30 rows and finds that Ada has been visited 3 times."
                        "\n\n"
                        "Three guards are available, and production queries often combine two of them:"
                        "\n\n"
                        "- a path guard: carry the visited ids in a string such as /1/3/6/ and refuse a step to a node whose delimited id is already in it, so that no path visits a node twice;"
                        "\n"
                        "- a depth guard, such as WHERE depth < 20, which bounds the work but still returns repeated walks when a cycle exists;"
                        "\n"
                        "- a LIMIT inside the CTE, a last-resort fuse."
                        "\n\n"
                        "The delimiters are essential: searching the path 10/11/ for the text 1 finds it, and would wrongly refuse to visit employee 1. A cycle that the guard detects should also be reported, because a loop in a reporting line is a data error that someone has to fix."
                    ),
                },
                {
                    "title": "Roll-ups and generated rows",
                    "body": (
                        "Two patterns cover most recursive queries in analytics. The first walks down from every node at once: the anchor selects all nodes, every row carries its starting node as top, and grouping the result by top gives the size and total of every node's subtree in one query. Step 4 of the build uses it for each manager's salary cost. Its cost is the sum of all subtree sizes, roughly n times the depth for a balanced tree and n(n + 1)/2 for a single chain of n nodes, so it suits organisation charts and category trees, not graphs with millions of nodes."
                        "\n\n"
                        "The second pattern generates rows from nothing: integer sequences, calendars of days or months, and the month offsets 0 to 11 used by the cohort query in the build. The date functions do the calendar arithmetic, so date(day, '+1 day') and date(m, '+1 month') handle month lengths and leap years and the recursion only has to stop at the right place. PostgreSQL offers generate_series for the same purpose; the recursive form works in any database that supports WITH RECURSIVE."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: walking the build's organisation chart",
                "body": (
                    "The chart in Step 4 of the build has 12 employees under Ada. The guarded recursive CTE that starts at Ada returns one row per employee with its depth: Ada at depth 0; Bo and Cy at depth 1; Di, Ed, Fay and Gus at depth 2; Hal, Ida and Jo at depth 3; Kai and Lu at depth 4. Grouping the walk by depth gives the salary bill of each level: 150,000, 215,000, 300,000, 165,000 and 89,000, which add up to 919,000."
                    "\n\n"
                    "Starting a walk at every employee and grouping by the starting point gives each manager's span. Bo has 4 people below, Di, Ed, Hal and Ida, and that part of the organisation costs 375,000 including Bo's own salary; Cy has 5 people below and costs 394,000."
                    "\n\n"
                    "Now corrupt one row: Ada's manager_id becomes 11, Kai, who is four levels below Ada. An unguarded walk from Ada reaches Kai, steps back up to Ada and starts again. Stopped after 30 rows, it has visited Ada 3 times and reached depth 12 in a chart whose deepest employee is at depth 4. With the path guard the same walk ends after exactly 12 rows, one per employee."
                ),
            },
            "code": {
                "title": "UNION, depth limits and path guards on a cyclic graph",
                "source": _CODE_RECURSION,
                "explanation": "With UNION, the walk from a around the cycle a, b, c stops by itself and finds a, b, c and d, because the second a is identical to the first and is discarded. Adding a depth column makes every row new: with a limit of 7 the query returns 10 rows and stops only because of the limit. The path guard returns each node once, at depths 0 to 3, ending with the path /a/b/c/d/. The last query generates the first day of 12 months, from 2024-01-01 to 2024-12-01.",
            },
            "practice": [
                "In Step 4 of the build notebook, extend org_chart_sql so that it also returns the rows the guard refused, and use them to report the manager link that closes the cycle in the faulty chart.",
                "Rewrite daily_revenue_sql from Step 4 to return one row per month of 2024 with the number of orders, using date(m, '+1 month') in the recursive step.",
                "Write a recursive CTE that returns the chain of managers above Lu (emp_id 12), from Lu up to Ada, with the number of levels between them.",
                "Split the cohort query in the integration section of the build notebook into its CTEs, run each stage on its own and write down the grain of each.",
            ],
            "build_step": 4,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Query plans",
            "definition": "A query plan is the database's chosen execution tree of scans, joins, sorts and aggregations, and EXPLAIN shows its estimated cost and row counts.",
            "application": "EXPLAIN ANALYZE on a slow report reveals whether the time goes to a sequential scan, a nested loop with a bad row estimate, or a large sort.",
            "pitfall": "Reading only the top-level cost hides a misestimated inner node whose actual rows differ from the estimate by orders of magnitude, which is usually the real cause.",
            "objectives": [
                "Turn the rows of EXPLAIN QUERY PLAN into a tree and name each node's access path, as plan_tree and plan_summary do in Step 7 of the build.",
                "Recognise the plan patterns that dominate cost: full scans inside loops, correlated subqueries, temporary B-trees and automatic indexes.",
                "Compare the planner's row estimate from sqlite_stat1 with the actual row count of a skewed key, and explain how such a misestimate can produce a bad plan.",
            ],
            "sections": [
                {
                    "title": "What the planner decides",
                    "body": (
                        "A SQL statement fixes the result, not the method. For a query that joins orders to customers and filters by region, the planner chooses which table to read first, whether to read a whole table or search an index, in which order to join, and whether to sort or to use an index that already delivers rows in order. Choices that return the same rows can differ in cost by factors of thousands."
                        "\n\n"
                        "The choice is made by comparing estimates. The planner estimates how many rows each step will produce, from table sizes and, where they exist, statistics gathered by ANALYZE, and how much work each access path needs per row, and it picks the cheapest plan it finds. The plan is a tree: leaves read tables or indexes, inner nodes join, sort, group or evaluate subqueries, and the root produces the result."
                        "\n\n"
                        "Reading a plan answers two questions: what will be read, and how often. The second matters more. One scan of a 40,000-row table is fast; the same scan inside a loop over 40,000 outer rows, which is what a correlated subquery without an index does, is 1.6 billion row reads."
                    ),
                },
                {
                    "title": "Reading SQLite's EXPLAIN QUERY PLAN",
                    "body": (
                        "EXPLAIN QUERY PLAN followed by a query returns rows (id, parent, notused, detail). Each row is a node; parent is the id of the enclosing node, or 0 at the top, and parents come before their children, so the tree can be rebuilt in one pass, which is what plan_tree does in Step 7 of the build. The detail text carries the information:"
                        "\n\n"
                        "- SCAN t reads every row of t; SCAN t USING COVERING INDEX i reads every entry of an index instead;"
                        "\n"
                        "- SEARCH t USING INDEX i (a=? AND b>?) reads only a range of the index, and the parenthesis shows which columns bound it;"
                        "\n"
                        "- USE TEMP B-TREE FOR ORDER BY, GROUP BY or DISTINCT is a sort;"
                        "\n"
                        "- CORRELATED SCALAR SUBQUERY is a subquery that runs again for every outer row, and its children are what each run reads;"
                        "\n"
                        "- AUTOMATIC INDEX means SQLite builds a temporary index for this query because no suitable one exists, a strong hint that a permanent index would help."
                        "\n\n"
                        "A join appears as consecutive SCAN or SEARCH lines: the first is the outer loop, and each later line runs once per row of the loops before it. The wording varies between versions, older ones printing SCAN TABLE orders AS o where newer ones print SCAN o, so code that parses plans should normalise the text first."
                    ),
                },
                {
                    "title": "Estimates, statistics and misestimates",
                    "body": (
                        "SQLite's plan shows neither costs nor row counts. PostgreSQL's EXPLAIN prints an estimated cost and an estimated number of rows for every node, and EXPLAIN ANALYZE runs the query and adds the actual rows and time per node. Comparing estimated with actual rows node by node is the core of tuning there: a node whose estimate is wrong by a factor of 100 usually explains a poor join order or a nested loop chosen for an input that turned out to be large."
                        "\n\n"
                        "SQLite's estimates come from the table sqlite_stat1, which ANALYZE fills. For each index it stores the number of entries and the average number of rows for each distinct value of the leading columns. An average cannot see skew. In the build's shop, the statistics for the index on customer_id read 40000 23, so the planner expects 23 orders for any customer, while customer 1 has 2,083, about 90 times more. A plan chosen for the typical customer is then used for the heavy one."
                        "\n\n"
                        "Without EXPLAIN ANALYZE, the SQLite counterpart is to measure: count the rows each stage really produces with small queries, and measure the whole query in instructions or seconds, as Step 8 of the build does."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reading three plans from the build",
                "body": (
                    "In Step 7 of the build, plans on the 40,000-order shop tell three different stories."
                    "\n\n"
                    "The join of orders to customers reads SCAN o, then SEARCH c USING INTEGER PRIMARY KEY (rowid=?), then USE TEMP B-TREE FOR GROUP BY. The outer loop reads all 40,000 orders once; for each order the customer is found by its row id in about log₂ 2,000 ≈ 11 comparisons; and the result is sorted for grouping. That is close to the cheapest possible plan for this query."
                    "\n\n"
                    "The correlated subquery that compares each order with its customer's average reads SCAN o, then CORRELATED SCALAR SUBQUERY 1 with the child SCAN p. The child runs once per outer row: 40,000 × 40,000 = 1.6 billion row reads. Without an index on customer_id, no better plan exists for this way of writing the query."
                    "\n\n"
                    "The window version of the same question reads orders once inside a co-routine and sorts the rows once, USE TEMP B-TREE FOR ORDER BY: one scan and one sort of 40,000 rows. The plans rank the formulations before anything is timed, and Step 8 confirms the ranking with measurements."
                ),
            },
            "code": {
                "title": "A plan before and after an index, and what ANALYZE believes",
                "source": _CODE_PLANS,
                "explanation": "Without an index the lookup of customer 1 is SCAN orders; after CREATE INDEX it is SEARCH orders USING INDEX orders_customer (customer_id=?). The correlated subquery now searches that index once per outer row, as the indented child line shows, instead of scanning the table. After ANALYZE, sqlite_stat1 stores '20000 20': 20,000 entries and about 20 rows per customer. Customer 1 actually has 2,027 rows and customer 2 has 14, so for the heavy key the estimate is about 100 times too low.",
            },
            "practice": [
                "In Step 7 of the build notebook, run plan_tree and plan_summary on the cohort query from the integration section and identify which stages are materialised and where automatic indexes are built.",
                "Write a query on the shop whose plan contains USE TEMP B-TREE FOR ORDER BY, then create an index that removes that line, and confirm the change with plan_details.",
                "Run ANALYZE on the shop after creating an index on orders(day), read its row in sqlite_stat1, and compare the average rows per day with the actual count on the busiest day.",
            ],
            "build_step": 7,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Indexes",
            "definition": "An index is an auxiliary data structure, usually a B-tree, that lets the database find rows by key without scanning the whole table, at the cost of write amplification and storage.",
            "application": "A composite index on customer_id and created_at supports both equality filtering by customer and an ordered range scan of that customer's recent orders.",
            "pitfall": "Wrapping an indexed column in a function such as lower(email) prevents the plain index from being used unless a matching expression index exists.",
            "objectives": [
                "Explain why a B-tree index finds a key in about log₂ N comparisons, and estimate how many levels a tree over N entries needs.",
                "Choose the column order of a composite index for a given mix of equality and range predicates, and recognise when a query cannot use it, as compare_index shows in Step 8 of the build.",
                "Measure both the read benefit and the write cost of an index in virtual-machine instructions before deciding to keep it.",
            ],
            "sections": [
                {
                    "title": "How a B-tree finds a key",
                    "body": (
                        "An index stores (key, row id) entries sorted by key in a B-tree, a balanced tree of pages: each inner page holds many keys with pointers to the pages between them, and the leaves hold the entries. Finding a key means descending from the root and choosing one child per level by a binary search within the page. With f entries per page, a tree over N entries has about"
                        "\n\n"
                        "    height = ⌈log_f N⌉"
                        "\n\n"
                        "levels, and the total number of comparisons is about log₂ N whatever f is. With 100 entries per page, 40,000 entries need 3 levels and 4 million need 4. A range read, such as all orders of one customer, descends once and then reads the matching entries in order."
                        "\n\n"
                        "For each matching entry the database must still fetch the row from the table, a second search by row id, unless the index contains every column the query uses. Such a covering index answers the query on its own, and SQLite reports it as USING COVERING INDEX. A column declared INTEGER PRIMARY KEY needs no separate index in SQLite, because it is the row id by which the table itself is organised."
                    ),
                },
                {
                    "title": "Column order in composite indexes",
                    "body": (
                        "A composite index on (customer_id, day) is sorted by customer_id and, within each customer, by day, like a telephone directory sorted by surname and then by first name. A query can use it for one contiguous range of entries, which gives the leftmost-prefix rule:"
                        "\n\n"
                        "- customer_id = ? uses the first column;"
                        "\n"
                        "- customer_id = ? AND day >= ? uses both: one range within one customer;"
                        "\n"
                        "- day = ? alone cannot be served by one range, because each customer's days are stored in a separate part of the index (after ANALYZE, SQLite may skip-scan it, searching each customer's part in turn, which pays only when the first column has few distinct values);"
                        "\n"
                        "- customer_id > ? AND day = ? searches on customer_id only, because across a range of customers the days are no longer sorted."
                        "\n\n"
                        "Hence the usual guidance: equality columns first, then at most one range column, then any columns that only make the index covering. In Step 8 of the build, the (customer_id, day) index cut a customer-and-date query from 120,072 instructions to 37 and left a day-only query unchanged at 120,211."
                    ),
                },
                {
                    "title": "When an index cannot be used",
                    "body": (
                        "An index stores the column's values in sorted order, so it can only serve predicates that compare those stored values with something fixed. The common ways to lose it:"
                        "\n\n"
                        "- a function on the column, such as lower(email) = ? or substr(day, 1, 7) = ?; rewrite the condition as a range on the raw column, or create an expression index on exactly that expression;"
                        "\n"
                        "- a pattern with a leading wildcard, such as LIKE '%son', which no sorted order can serve;"
                        "\n"
                        "- a type or collation mismatch between the value and the column, which forces a conversion of the stored values."
                        "\n\n"
                        "Low selectivity is the other limit. If a predicate matches a large fraction of the table, reading the index and then fetching most rows one by one can cost more than a plain scan, and the planner may rightly ignore the index. An index pays off for predicates that match a small fraction of the rows, which is why the statistics described in the lesson on query plans matter."
                    ),
                },
                {
                    "title": "What indexes cost",
                    "body": (
                        "Every index is a second, sorted copy of its columns, and every INSERT, every DELETE and every UPDATE of an indexed column must change it. Step 8 of the build measures this: copying 3,000 orders costs 60,016 virtual-machine instructions with no secondary index, 75,017 with one (25% more) and 99,019 with three (65% more). Indexes also take space, and the planner considers each of them for every query."
                        "\n\n"
                        "Keeping an index is therefore an economic decision, made with measurements of the real workload: the read savings multiplied by how often each query runs, against the write cost multiplied by how often rows change. A reporting table loaded once a night and queried all day can carry many indexes; a table that receives thousands of inserts per second should carry only those its critical queries need. An index that no query uses is pure cost. Measuring before and after, with compare_index from Step 8, keeps the decision honest."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: six index experiments on the build's shop",
                "body": (
                    "Step 8 of the build runs one query before and after one index, each time on a fresh copy of the 40,000-order shop, and counts the virtual-machine instructions."
                    "\n\n"
                    "- The customer lookup falls from 120,063 instructions to 144 with an index on customer_id, 834 times fewer. The scan costs about 3 instructions per row; the search needs about log₂ 40,000 ≈ 15 comparisons to find the first entry and then reads only customer 7's 26 orders."
                    "\n"
                    "- The customer-and-date query falls from 120,072 instructions to 37 with an index on (customer_id, day), and to 32 when amount_pence is added to make the index covering."
                    "\n"
                    "- A filter on day alone stays at 120,211 instructions with the (customer_id, day) index, because the leading column is missing and, without ANALYZE, SQLite does not try a skip-scan."
                    "\n"
                    "- lower(email) = ? stays at 8,009 instructions with a plain index on email, although the plan changes to a scan of that index; an index on lower(email) itself brings it down to 14."
                    "\n\n"
                    "The clock agrees in direction but not in size. When the notebook was written, the indexed customer lookup was about 180 times faster, not 834 times, because fixed per-query costs dominate a query that does almost nothing."
                ),
            },
            "code": {
                "title": "Composite index order and a covering index",
                "source": _CODE_INDEXES,
                "explanation": "Without an index the customer-and-date query scans all 30,000 rows in 90,192 instructions. The (customer_id, day) index serves both conditions with one range, 167 instructions, and returns the same sum, 10529. Without statistics the same index is not used for the day-only filter, which still costs 90,175 instructions; an index on day brings it to 424. Adding amount to make a covering index saves 31 more instructions, 136 against 167, because the table rows are no longer fetched. The counts are from SQLite 3.54.1 and differ somewhat between versions.",
            },
            "practice": [
                "In Step 8 of the build notebook, run compare_index for SELECT COUNT(*) FROM orders WHERE customer_id = ? AND day BETWEEN ? AND ? with an index on (customer_id, day) and then one on (day, customer_id), and explain the difference.",
                "Use compare_index from Step 8 to test whether an index on orders(amount_pence) helps WHERE amount_pence > 10000 and WHERE amount_pence > 500, and relate the results to the fraction of rows each condition matches.",
                "Rewrite WHERE substr(day, 1, 7) = '2024-03' as a range on day, and confirm with plan_details from Step 7 that an index on day is then used.",
                "With vm_steps from Step 8, measure the cost of inserting 3,000 rows into a table with the covering index (customer_id, day, amount_pence), and compare it with the single-column indexes measured in Step 8.",
            ],
            "build_step": 8,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Joins at scale",
            "definition": "Join algorithms include nested loops, hash joins and merge joins, and the optimizer picks among them based on table sizes, sort order, indexes and available memory.",
            "application": "Joining a large fact table to a small dimension usually favours a hash join with the dimension broadcast, while joining two large sorted tables can favour a merge join.",
            "pitfall": "Joining on columns with mismatched types or differing collations can force implicit casts and defeat indexes, turning a fast lookup into a full scan.",
            "objectives": [
                "Estimate the cost of nested-loop, indexed nested-loop, hash and merge joins from the sizes of their inputs.",
                "Read the loop order and the inner access path of a SQLite join from its plan, and recognise an automatic index.",
                "Predict a join's row count from the key relationship, and use EXISTS or NOT EXISTS when only existence matters, as semi_join and anti_join do in Step 6 of the build.",
            ],
            "sections": [
                {
                    "title": "Join algorithms and their costs",
                    "body": (
                        "Every join pairs the rows of two inputs whose keys match. Databases use a few basic algorithms; with n outer rows and m inner rows:"
                        "\n\n"
                        "- Nested loop: for each outer row, scan the inner input, about n × m comparisons. Acceptable only when one side is tiny."
                        "\n"
                        "- Indexed nested loop: for each outer row, search an index on the inner key, about n × log₂ m comparisons plus one fetch per match."
                        "\n"
                        "- Hash join: build a hash table on the smaller input's key, then probe it once per row of the other, about n + m operations and memory for the hash table."
                        "\n"
                        "- Merge join: sort both inputs by key and walk through them together, n + m steps if both are already sorted, otherwise the cost of the sorts, about n log₂ n + m log₂ m comparisons."
                        "\n\n"
                        "For 40,000 orders and 2,000 customers this means 80 million comparisons for a plain nested loop, about 439,000 for an indexed one, about 42,000 operations for a hash join and about 633,000 comparisons to sort both inputs for a merge join. PostgreSQL and most analytical databases choose among several of these algorithms. SQLite executes every join as a nested loop and relies on indexes, permanent or automatic, to make the inner side fast."
                    ),
                },
                {
                    "title": "Joins in SQLite's plans",
                    "body": (
                        "In SQLite's EXPLAIN QUERY PLAN a join appears as consecutive lines, outermost loop first. SCAN o followed by SEARCH c USING INTEGER PRIMARY KEY (rowid=?) means: read every order, and for each one find its customer by row id. The planner chooses the order of the loops; typically the side that can be searched through an index goes inside, and the side with a selective filter, or without a useful index, goes outside."
                        "\n\n"
                        "When the inner side has no index on the join key, SQLite can build one for the duration of the query, reported as AUTOMATIC INDEX or AUTOMATIC COVERING INDEX. Building it costs one pass over the inner table and a sort, about m log₂ m, after which every probe is a search. Recent versions may also add a Bloom filter, a compact bit array that rejects most keys without a match before any search. In Step 7 of the build, the anti join written as a LEFT JOIN is planned this way, while the same question written with NOT EXISTS is planned as a scan of orders for every customer, which stops at the first match but reads all 40,000 orders for each of the 244 customers without one: about 20 ms against about 0.9 s when the notebook was written."
                        "\n\n"
                        "An automatic index in the plan of a query that runs often is a signal: the database builds, uses and throws away an index that you could keep."
                    ),
                },
                {
                    "title": "Cardinality and fan-out",
                    "body": (
                        "The number of rows a join returns is fixed by the key relationship, not by the algorithm. Joining each order to its one customer, many-to-one, returns one row per order. Joining customers to orders, one-to-many, also returns one row per order, so a customer with 30 orders appears 30 times, and a customer attribute summed after the join is counted 30 times. When the key is duplicated on both sides, many-to-many, each key returns the product of its two counts, which is how one duplicated row in a dimension table doubles a customer's revenue."
                        "\n\n"
                        "Two habits keep joins honest. State the expected grain of the result before writing the join, and check it afterwards by counting rows per key, as grain_report does in Step 9 of the build. And when the question is only whether a match exists, use a semi join, EXISTS or IN, which returns each left row at most once whatever the number of matches. For the absence of a match use NOT EXISTS or a LEFT JOIN with an IS NULL test, not NOT IN, which returns nothing as soon as the subquery contains a NULL. On the build's shop, EXISTS finds 1,756 customers with orders, while the plain join returns 39,576 rows."
                    ),
                },
                {
                    "title": "Keys of different types",
                    "body": (
                        "A join is fast and correct only if both sides compare the same kind of value. When an integer key is stored as text in one table, for example customer 42 as '0042', every comparison needs a conversion, and when a database converts the stored column values rather than the constant, that column's index cannot be searched. In SQLite, type affinity decides which side is converted: comparing an INTEGER column with a TEXT column converts the text to a number, so the join still matches '0042' with 42, but an index on the text column can no longer drive the lookup, and the planner reverses the join to scan the text side instead."
                        "\n\n"
                        "The mismatch also changes answers. With the key stored as '0042', the filter customer_ref = 42 converts 42 to the text '42' and finds no rows, although the join found every one of them. Different collations, such as case-sensitive and case-insensitive text, cause the same two problems for string keys. The fix belongs in the schema: store each key with one type everywhere and declare it consistently."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: costing a join before running it",
                "body": (
                    "The build's shop joins 40,000 orders to 2,000 customers. The sizes alone rank the strategies before anything runs. A nested loop that scans all customers for every order makes 40,000 × 2,000 = 80,000,000 comparisons. Searching an index on the customer key instead costs about 40,000 × log₂ 2,000 ≈ 40,000 × 10.97 ≈ 439,000 comparisons. A hash join builds a table of the 2,000 customers and probes it 40,000 times, about 42,000 operations. A merge join on unsorted inputs needs about 40,000 × log₂ 40,000 + 2,000 × log₂ 2,000 ≈ 633,000 comparisons for its two sorts."
                    "\n\n"
                    "SQLite's actual plan, printed in Step 7 of the build, is SCAN o followed by SEARCH c USING INTEGER PRIMARY KEY: the indexed nested loop, because customer_id is the customers table's row id."
                    "\n\n"
                    "No algorithm changes the size of the result: 39,576 rows, one per order with a known customer. The 424 guest orders have no matching customer, so the inner join drops them; a LEFT JOIN would keep them with NULL customer columns, and a report built on the inner join silently leaves out their revenue."
                ),
            },
            "code": {
                "title": "The same join with integer keys and with keys stored as text",
                "source": _CODE_JOINS,
                "explanation": "Both joins find the same 1250 orders of North customers. With integer keys on both sides, the plan scans customers and searches orders through the index, 5,513 instructions. With the key stored as text, the index on customer_ref cannot drive the lookup: the plan scans the whole index on orders_text and searches customers instead, 26,264 instructions, almost five times as many. The filter customer_ref = 42 finds 0 rows, while customer_ref = '0042' finds 10. The counts are from SQLite 3.54.1 and differ somewhat between versions.",
            },
            "practice": [
                "In Step 6 of the build notebook, time the semi join written as EXISTS, as IN and as a JOIN with DISTINCT, and compare their plans with plan_tree from Step 7.",
                "Create an index on orders(customer_id) in the shop and rerun the seven spellings of Step 6: which timings change, and which plans explain the change?",
                "On the fixture of Step 9, write a query that returns revenue per customer through a join to customers, and show with grain_report and query_tests how the duplicated row for customer 2 changes the result.",
            ],
            "build_step": 6,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Analytical patterns",
            "definition": "Analytical SQL patterns are reusable query shapes such as gaps and islands, top-N per group, sessionisation and pivot-by-case that answer recurring business questions.",
            "application": "Sessionising clickstream events accumulates a new-session flag whenever the gap from the previous event exceeds the inactivity threshold.",
            "pitfall": "Sessionising with a fixed time bucket instead of an inactivity gap splits one visit across buckets and merges unrelated visits at the boundary.",
            "objectives": [
                "Derive the date-minus-row-number identity behind gaps and islands and apply it to event data with duplicates, as islands and login_streaks_sql do in Step 5 of the build.",
                "Sessionise an event stream with LAG, a new-session flag and a running sum, and compare sessions defined by an inactivity gap with fixed time buckets.",
                "Recognise top-N per group, deduplication, pivot by CASE and change detection as reusable query shapes, and write each with window functions or conditional aggregation.",
            ],
            "sections": [
                {
                    "title": "Gaps and islands",
                    "body": (
                        "Many questions ask for runs: streaks of consecutive active days, periods in which a sensor stayed above a threshold, blocks of consecutive ticket numbers. Number each entity's distinct values in order with ROW_NUMBER, r = 1, 2, 3, ..., and express the values as integers d, such as day numbers. Inside a run of consecutive values, d and r both increase by exactly 1 per row, so"
                        "\n\n"
                        "    d − r = constant within a run"
                        "\n\n"
                        "and after a gap of g missing values, d jumps by g + 1 while r still increases by 1, so d − r grows by g. Grouping by entity and d − r therefore gives one group per island, and MIN, MAX and COUNT of each group give its start, end and length. The gaps are the spaces between consecutive islands, which LAG over the island starts reveals."
                        "\n\n"
                        "The identity needs distinct values. With two events on the same day, the day number repeats while the row number does not, and d − r changes in the middle of a run. Either select the distinct days first or use DENSE_RANK, which gives repeated values the same number. In Step 5 of the build, the query without DISTINCT finds 9,263 'streaks' instead of 456."
                    ),
                },
                {
                    "title": "Sessionisation",
                    "body": (
                        "A session is a burst of activity separated from the next one by a period of inactivity. The standard query has three steps:"
                        "\n\n"
                        "1. For each event, find the previous event of the same user with LAG(t) OVER (PARTITION BY user ORDER BY t)."
                        "\n"
                        "2. Flag a new session when there is no previous event or the gap exceeds the threshold: CASE WHEN t − previous ≤ 1800 THEN 0 ELSE 1 END."
                        "\n"
                        "3. Number the sessions with a running sum of the flags: SUM(flag) OVER (PARTITION BY user ORDER BY t ROWS UNBOUNDED PRECEDING)."
                        "\n\n"
                        "For a user's first event the previous timestamp is NULL, the comparison with NULL is not true, and the ELSE branch correctly starts session 1. The ROWS frame matters when two events share a timestamp: under the default RANGE frame they would share a running sum. That happens to be harmless here, because the second of two identical timestamps never starts a session, but writing ROWS avoids relying on it."
                        "\n\n"
                        "The threshold is a modelling decision, often 30 minutes for web analytics. Report how sensitive the session count is to it before comparing session counts between products or periods."
                    ),
                },
                {
                    "title": "More reusable shapes",
                    "body": (
                        "A few other shapes recur often enough to recognise on sight:"
                        "\n\n"
                        "- Top-N per group: rank in a subquery and filter outside; the lesson on ranking covers the choice of function."
                        "\n"
                        "- Deduplication: ROW_NUMBER() OVER (PARTITION BY key ORDER BY loaded_at DESC) = 1 keeps the latest version of each record."
                        "\n"
                        "- Pivot by CASE: conditional aggregation turns categories into columns, as in SUM(CASE WHEN channel = 'web' THEN amount ELSE 0 END) AS web, one such column per category, all in one pass over the data."
                        "\n"
                        "- Change detection: comparing LAG(status) with status marks the rows where a value changes, and a running sum of the marks numbers the periods between changes, which is the sessionisation trick applied to states."
                        "\n"
                        "- Before and after: LAG and LEAD put the previous and the next row beside the current one, so differences, growth rates and times between events need no self-join."
                        "\n\n"
                        "Each shape is a window function or a conditional aggregate over rows that keep their identity, which is why they compose: the output of one is valid input to the next, and a CTE per shape keeps a long query readable."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one user's morning, two ways",
                "body": (
                    "A user clicks at 09:00, 09:10, 09:55, 10:20 and 11:30 on 1 March. The gaps between clicks are 10, 45, 25 and 70 minutes. With a 30-minute inactivity threshold the new-session flags are 1 (the first click), 0, 1, 0 and 1, and their running sum numbers the sessions 1, 1, 2, 2 and 3: three visits."
                    "\n\n"
                    "Clock-hour buckets tell a different story. The hours are 09, 09, 09, 10 and 11, so the first bucket merges the first visit with the start of the second, and the second visit is split between the 09 and 10 buckets. Counting buckets would also report three, but not the same three: the agreement in the total is a coincidence. On the full activity log in Step 5 of the build, the gap rule finds 3,412 sessions in 12,631 events, and fixed 30-minute buckets would cut 1,219 of them, 35.7%, into two or more pieces."
                    "\n\n"
                    "The same user was active on 1, 2, 4 and 5 March. Numbering those distinct days 1 to 4 and subtracting the numbers from the days of the month gives 0, 0, 1 and 1: two islands, 1 to 2 March and 4 to 5 March, of 2 days each."
                ),
            },
            "code": {
                "title": "Sessions, islands and a pivot on one click log",
                "source": _CODE_PATTERNS,
                "explanation": "The five clicks on 1 March fall into sessions 1, 1, 2, 2 and 3, while their clock hours are 09, 09, 09, 10 and 11: hour buckets would put clicks of sessions 1 and 2 together in hour 09 and split session 2 across 09 and 10. The distinct active days minus their row numbers give two islands of 2 days, 1 to 2 March and 4 to 5 March. The pivot by CASE counts 5 clicks on 1 March and 3 later, in a single pass.",
            },
            "practice": [
                "In Step 5 of the build notebook, rerun the session comparison with thresholds of 10, 30 and 60 minutes, and report how the number of sessions changes.",
                "Rewrite login_streaks_sql from Step 5 with DENSE_RANK instead of SELECT DISTINCT, and check that it still returns 456 streaks.",
                "Extend login_streaks_sql to return, for each user, the longest gap in days between two consecutive streaks, using LAG over the streaks.",
                "Write a pivot-by-CASE query that returns, for each region of the shop, the revenue of each quarter of 2024 in four columns.",
            ],
            "build_step": 5,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Date spines",
            "definition": "A date spine is a complete sequence of dates or periods joined to sparse event data so that periods with no activity appear as zeros rather than disappearing.",
            "application": "A generate_series calendar left-joined to daily orders produces every day in the reporting window, including days with no orders.",
            "pitfall": "Grouping timestamps into months and joining to a date spine without aligning timezones can shift events into the adjacent period.",
            "objectives": [
                "Explain why GROUP BY on sparse event data drops empty periods, and how that biases averages, moving windows and charts.",
                "Generate a calendar with a recursive CTE, left-join the facts to it, and count correctly with COUNT(column) and COALESCE, as daily_revenue_sql does in Step 4 of the build.",
                "Assign timestamps to periods with half-open intervals in an explicit time zone.",
            ],
            "sections": [
                {
                    "title": "Why empty periods vanish",
                    "body": (
                        "GROUP BY returns one row per key that occurs in the data. A day without orders has no rows, so it has no group and no output row: the report does not say 0, it says nothing. Downstream, the silence is misread. A chart draws a straight line across the missing day. A moving average over 7 rows spans more than 7 days. An average per day divides by the number of days with activity instead of the number of calendar days."
                        "\n\n"
                        "In the build's tiny shop, the first week of January has orders on 4 of its 7 days. Grouping by day returns 4 rows, and the average revenue per day computed from them is 4,049.75 pence, while the average over the 7 calendar days is 2,314.14 pence. Both are correct averages of different things, and the first is usually not the one the reader thinks it is."
                        "\n\n"
                        "The remedy is to start from the complete list of periods, the spine, and attach the facts to it, so that every period has a row and empty periods carry explicit zeros. The spine also documents the reporting window: a reader can see which days were considered, not only which days had data."
                    ),
                },
                {
                    "title": "Building and joining a spine",
                    "body": (
                        "A spine is a one-column table of every period in the reporting window. It can be a permanent calendar table, often with extra columns such as weekday, fiscal period and public holiday, or it can be generated inside the query. PostgreSQL's generate_series produces one directly; in SQLite a recursive CTE does:"
                        "\n\n"
                        "    WITH RECURSIVE spine(day) AS (SELECT :start WHERE :start <= :end UNION ALL SELECT date(day, '+1 day') FROM spine WHERE day < :end)"
                        "\n\n"
                        "The facts are joined from the spine's side, spine LEFT JOIN orders, so that spine rows without a match survive with NULL order columns. Three details decide whether the empty days come out right. COUNT(o.order_id) counts only matched rows and gives 0 on an empty day, while COUNT(*) counts the spine row itself and gives 1. SUM over no matched rows is NULL, so COALESCE(SUM(o.amount_pence), 0) is needed for a zero. And a WHERE condition on an order column, such as WHERE o.amount_pence > 1000, removes the NULL rows and silently turns the LEFT JOIN back into an inner join; conditions on the joined table belong in the ON clause."
                    ),
                },
                {
                    "title": "Boundaries and time zones",
                    "body": (
                        "Assigning a timestamp to a period compares it with the period's boundaries, and the safe comparison is half-open: start ≤ t < next start. BETWEEN includes both ends, so BETWEEN '2024-01-01' AND '2024-01-31' on timestamp text excludes everything after midnight on 31 January, because '2024-01-31 18:30:00' sorts after '2024-01-31'. Half-open intervals also tile the time line without overlap, so no event is counted in two periods, and they compare the raw column, so an index on it can serve the join."
                        "\n\n"
                        "Time zones move boundaries. A day or a month is a local idea, while timestamps are best stored in UTC. An order at 23:30 UTC on 4 January belongs to 5 January for a business one hour ahead of UTC, and in a monthly report an order at 23:30 UTC on 31 January can belong to February. Convert to the reporting zone first, then cut into periods, and build the spine in the same zone. SQLite applies fixed offsets with modifiers such as date(ts, '+1 hour'); where daylight saving time changes the offset during the year, the conversion belongs in a calendar table or in application code that knows the zone's rules."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one week of the tiny shop",
                "body": (
                    "The tiny shop's orders from 1 to 7 January bring 3,000, 4,000, 7,499 and 1,700 pence on 1, 2, 4 and 6 January and nothing on the other three days, 16,199 pence in all. A spine of seven days left-joined to the orders produces seven rows, with zeros on 3, 5 and 7 January."
                    "\n\n"
                    "The two averages differ by the factor 7/4: 16,199 / 4 = 4,049.75 pence per active day against 16,199 / 7 = 2,314.14 pence per calendar day. Counting orders per day, COUNT(o.order_id) gives 2, 1, 0, 3, 0, 2 and 0, which add up to the 8 orders, while COUNT(*) gives 1 on each empty day and a total of 11."
                    "\n\n"
                    "Give the orders timestamps in UTC, as the code below does, with order 6 placed at 23:30 on 4 January. For a business that reports one hour ahead of UTC, order 6 belongs to 5 January, and the local week has orders on five days instead of four. The spine is the same in both cases; the assignment of the facts to it is not."
                ),
            },
            "code": {
                "title": "A date spine, COUNT(*) against COUNT(column), and a time-zone shift",
                "source": _CODE_SPINE,
                "explanation": "The spine keeps all seven days. COUNT(o.order_id) gives 0 on 3, 5 and 7 January and 8 orders in total, while COUNT(*) counts the spine row on those days and totals 11. The shop takes 2.00 orders per active day but 1.14 per calendar day. Shifting the UTC timestamps one hour ahead moves order 6 to 5 January, which then has 1 order. The join compares the raw timestamp with a half-open interval, so an index on ordered_at could serve it.",
            },
            "practice": [
                "In Step 4 of the build notebook, change daily_revenue_sql to report weekly revenue for 2024 from a spine of Mondays, and check that the weeks add up to the year's 130,192,804 pence.",
                "Add the condition amount_pence > 1000 to daily_revenue_sql in Step 4 as a WHERE clause, note which days disappear, then move it into the ON clause and check that they return.",
                "Write a monthly spine with a recursive CTE and use it to report the number of customers in the shop who signed up in each month of 2024, including any month with none.",
            ],
            "build_step": 4,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": "Cohort queries",
            "definition": "A cohort query groups entities by a shared starting event and tracks a metric across periods since that start, commonly used for retention analysis.",
            "application": "Assigning each customer a first-purchase month and counting repeat purchases by months-since-first-purchase produces a retention triangle.",
            "pitfall": "Defining the cohort from all activity rather than from the first qualifying event lets returning customers re-enter later cohorts and overstates retention.",
            "objectives": [
                "Define a cohort from each entity's first qualifying event and compute a retention triangle of active fractions by periods since that event.",
                "Distinguish unobserved cells from zero cells, and average retention across cohorts only over the cohorts that have reached a given age.",
                "Test a cohort query by reconciling cohort sizes and active counts with independent control queries, as the integration section of the build notebook does.",
            ],
            "sections": [
                {
                    "title": "Anatomy of a cohort query",
                    "body": (
                        "A cohort analysis needs three decisions and four query stages. The decisions: which event makes an entity join (first purchase, sign-up, first login), which event counts as activity afterwards, and the length of a period (day, week or month). The stages:"
                        "\n\n"
                        "1. firsts: one row per entity with the period of its first qualifying event, its cohort."
                        "\n"
                        "2. activity: one row per entity and active period, with the offset k = period − cohort."
                        "\n"
                        "3. cohorts: the size of each cohort."
                        "\n"
                        "4. cells: the grid of cohorts and offsets, left-joined to activity, with each count divided by the cohort's size."
                        "\n\n"
                        "The integration section of the build writes exactly these stages as CTEs. Numbering months as 12 × year + month − 1 turns month arithmetic into subtraction, so k is a plain difference, also across years. The grid comes from a small recursive spine of offsets 0 to 11 joined to the cohorts, so that a month in which nobody from a cohort returned appears as 0 instead of disappearing."
                        "\n\n"
                        "Retention defined this way, active in month k, need not fall every month. An alternative, often called rolling or unbounded retention, counts the entities active in month k or later; it never rises, and it suits products that are used irregularly."
                    ),
                },
                {
                    "title": "Unobserved is not zero",
                    "body": (
                        "Cohorts are observed for different lengths of time. With data up to December, the January cohort has 12 observable months and the December cohort only 1. The cells beyond the data, the lower right of the triangle, are not zero retention; they are unknown. Writing them as 0 makes later cohorts look worse and drags every average down."
                        "\n\n"
                        "A cohort query should therefore produce only observed cells, those with cohort + k no later than the last observed period, and a display should leave the rest blank. Averages across cohorts must then be taken offset by offset, over the cohorts that have reached that offset: the mean retention in month 6 in the build averages the 6 cohorts from January to June, not all 12."
                        "\n\n"
                        "Two further effects need care. The last period is often incomplete, such as a month that has run for ten days, and including it understates that month's retention, so cut the data at the end of the last complete period. And cohorts of different sizes give estimates of different precision: in a cohort of 30 customers each customer moves the rate by 3.3 percentage points, so report each cohort's size next to its rates."
                    ),
                },
                {
                    "title": "Testing a cohort query",
                    "body": (
                        "A cohort query contains nearly every trap of analytical SQL at once, so it deserves explicit checks:"
                        "\n\n"
                        "- Grain: one row per cohort and offset, with no NULL keys."
                        "\n"
                        "- Sizes: the cohort sizes add up to the number of distinct entities with a qualifying event, computed by a separate COUNT(DISTINCT ...)."
                        "\n"
                        "- Activity: the active counts add up to the number of distinct (entity, period) pairs with activity."
                        "\n"
                        "- Offset zero: retention at k = 0 is exactly 1.0, because every entity is active in the period of its first event."
                        "\n"
                        "- Completeness: every period in the window appears as a cohort, or its absence is explained."
                        "\n\n"
                        "In the build these checks pass on the shop: 78 cells, cohort sizes that add up to the 1,756 customers who ordered, active counts that add up to the 7,877 distinct customer-months with an order, and retention 1.0 in every month 0. Running the same query and checks on a second seed guards against a query that only happens to work on the data it was written against."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: reading the build's retention triangle",
                "body": (
                    "The integration section of the build computes monthly retention for the shop's 2024 orders. The January cohort has 125 customers whose first order was in January. In February 116 of them ordered again, a retention of 116 / 125 = 0.928, and in April 104 did, 0.832. The triangle has 78 observed cells, 12 + 11 + ... + 1, because the December cohort has been observed only in December."
                    "\n\n"
                    "Month-1 retention ranges from 0.830 for the October cohort to 0.928 for January. Month-5 retention, observed for the seven cohorts from January to July, ranges from 0.454 to 0.554. The mean month-6 retention is 0.453 over the 6 cohorts observed for that long; averaging over all 12 cohorts with zeros for the 6 unobserved ones would halve it, and would be wrong."
                    "\n\n"
                    "The cohorts from January to November have between 125 and 190 customers, while December's has only 15: the simulation stops sign-ups on 25 November, so December's first orders come only from customers who signed up earlier and waited. A 15-customer cohort moves by 6.7 percentage points per customer, so its first-month figures deserve little weight. A second seed of the same simulation gives a month-6 mean of 0.422 over the same 6 cohorts, a reminder that differences of a few points between cohorts of this size can be noise."
                ),
            },
            "code": {
                "title": "A cohort triangle, and what goes wrong when cohorts are cut short",
                "source": _CODE_COHORTS,
                "explanation": "With the full history the February cohort has 3 customers, D, E and F, and a month-1 retention of 0.333. Restricting the data to orders from February makes January's customers A and B look new: A joins the February cohort, which grows to 4 customers with a month-1 retention of 0.5, and B appears as a March cohort of 1 with retention 0.0. The loyal customer A inflates a cohort it never belonged to.",
            },
            "practice": [
                "In the integration section of the build notebook, change COHORT_SQL to rolling retention, active in month k or later, and check that every cohort's retention now never rises.",
                "Compute the mean retention at each offset across cohorts weighted by cohort size, and compare it with the unweighted means printed for seeds 15 and 16 in the integration section.",
                "Rewrite COHORT_SQL for weekly cohorts and run query_tests from Step 9 of the build on the result.",
                "Explain how the triangle would change if the cohort were defined by signup_day in the customers table instead of the first order, and which customers would then be included.",
            ],
        },
        # ── 11 ────────────────────────────────────────────────────────────────────
        {
            "title": "Query optimisation",
            "definition": "Query optimisation is the iterative process of measuring a query, identifying its dominant cost and changing the query, schema or statistics to reduce that cost.",
            "application": "Replacing a correlated EXISTS with a join, adding a covering index and refreshing stale statistics are typical fixes for a report that times out.",
            "pitfall": "Adding indexes for every filter without measuring can slow writes and mislead the planner, so optimisation should follow an observed bottleneck.",
            "objectives": [
                "Establish a repeatable baseline for a slow query with instruction counts and median timings on representative parameters, as vm_steps and median_seconds do in Step 8 of the build.",
                "Locate the dominant cost in a plan and choose between an index, a rewrite and fresh statistics as the fix.",
                "Verify that an optimised query returns exactly the same rows as the original before accepting it.",
            ],
            "sections": [
                {
                    "title": "Measure first",
                    "body": (
                        "Optimisation starts with a number, not a hunch. Record how long the query takes and how much work it does, on data and parameters that represent real use, before changing anything. Three habits make the baseline trustworthy:"
                        "\n\n"
                        "- Repeat and take the median. A first run may pay for reading pages into memory or preparing the statement, and later runs vary with whatever else the machine is doing; the median of several runs is robust to both."
                        "\n"
                        "- Measure work as well as time. In SQLite, counting virtual-machine instructions with a progress handler gives the same number on every run of the same version, so a 1% change is visible where timings drift by more than that."
                        "\n"
                        "- Test the parameters that matter. A plan that is fast for a typical key can be slow for a heavy one: in the build's shop customer 1 has 2,083 orders while the average customer has about 23, so any query that loops over a customer's orders does about 90 times more work for that customer."
                        "\n\n"
                        "Then set a target, such as a report that must finish within a second, so that the work has an end and the effort stops when the target is met."
                    ),
                },
                {
                    "title": "Find the dominant cost",
                    "body": (
                        "Most slow analytical queries are slow for one of a few reasons, each visible in the plan:"
                        "\n\n"
                        "- a full scan where a few rows are wanted: SCAN on a large table under a selective filter;"
                        "\n"
                        "- work repeated for every row: a CORRELATED SCALAR SUBQUERY, or a join whose inner side is scanned for each outer row;"
                        "\n"
                        "- a large sort: USE TEMP B-TREE over many rows, for ORDER BY, GROUP BY, DISTINCT or a window;"
                        "\n"
                        "- rows carried further than needed: a join done before an aggregation that could have come first, or wide rows feeding a sort."
                        "\n\n"
                        "Only the dominant cost is worth attacking. If a query spends 95% of its time in one scan, halving everything else saves less than 3%. Find it by taking the query apart: run each CTE on its own, time the query without its ORDER BY, count the rows each stage produces. In SQLite, an AUTOMATIC INDEX in the plan of a frequent query is often the quickest win, because it names the index the database wished it had."
                    ),
                },
                {
                    "title": "Fixes, and proving they are correct",
                    "body": (
                        "Each fix has a price that must be weighed against its benefit:"
                        "\n\n"
                        "- An index removes a scan or a repeated scan, at the cost of slower writes and more storage; it must match the predicate, including any function applied to the column."
                        "\n"
                        "- A rewrite replaces repeated work by a single pass, such as a correlated subquery by a window function or by a join to a pre-aggregated table."
                        "\n"
                        "- Pre-aggregation shrinks the rows before a join: aggregate the orders to one row per customer, then join the customers, rather than join first and aggregate 40,000 rows."
                        "\n"
                        "- Fresh statistics from ANALYZE let the planner see current sizes and distributions; stale statistics after a large load are a classic cause of a sudden slowdown."
                        "\n\n"
                        "Every rewrite can change the answer, especially around NULLs and duplicates. In Step 8 of the build, replacing a correlated subquery by a window function made the query much faster and changed its answer from 15,364 orders to 15,527, because the window put the 424 guest orders into a NULL partition of their own. Only the version restricted to known customers, which gives 15,364 again, is a valid optimisation. Compare old and new results row for row before accepting any change."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three versions of one question",
                "body": (
                    "The question is how many orders are larger than their customer's average order. On a test table of 1,000 orders from 100 customers, of which 18 are guest orders with a NULL customer, the code below measures each formulation in virtual-machine instructions."
                    "\n\n"
                    "The correlated subquery without an index executes 4,035,395 instructions, because for each of the 1,000 orders it reads all 1,000 rows again. The window function executes 42,436, about 95 times fewer: one scan, one sort and one pass. An index on customer_id brings the correlated subquery down to 70,692 instructions, 57 times fewer than without it but still more than the window."
                    "\n\n"
                    "The answers are not all the same. The correlated subquery, with or without the index, counts 489 orders; the window function counts 498. The 9 extra orders are guest orders: the window compares them with the average of all guest orders, while in the correlated subquery p.customer_id = o.customer_id is never true for a NULL key. Adding WHERE customer_id IS NOT NULL to the window gives 489 at 43,704 instructions. The fastest correct version is that restricted window, and only a comparison of the answers revealed it."
                ),
            },
            "code": {
                "title": "A correlated subquery, a window and an index, measured",
                "source": _CODE_OPTIMISE,
                "explanation": "Each line prints a formulation's answer and its instruction count. The correlated subquery needs 4,035,395 instructions without an index and 70,692 with one; the window needs 42,436, or 43,704 when it is restricted to known customers. Three versions answer 489 and the unrestricted window answers 498, so the cheapest correct version is the restricted window. Instruction counts repeat exactly from run to run, which makes them a better yardstick than timings for small differences. The counts are from SQLite 3.54.1 and differ somewhat between versions.",
            },
            "practice": [
                "In Step 8 of the build notebook, measure the indexed correlated subquery restricted to customer 1 and to customer 7 with vm_steps, and explain the ratio from the number of orders each customer has.",
                "Rewrite the correlated subquery from Step 8 as a join to a pre-aggregated table of customer averages, check that it returns 15,364, and compare its instruction count with the window version's.",
                "Time the cohort query from the integration section with median_seconds, add one index you expect to help, and keep it only if the median improves by more than 10%.",
            ],
            "build_step": 8,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────
        {
            "title": "Testing SQL",
            "definition": "Testing SQL means checking that a query returns the intended rows at the intended grain under edge cases such as duplicates, nulls, empty periods and boundary dates.",
            "application": "A test fixture with known duplicates and null keys proves that a join preserves the claimed many-to-one relationship and that totals reconcile to a control query.",
            "pitfall": "Validating a query only on a clean sample misses duplicate-key inflation and null-propagation failures that appear on production data.",
            "objectives": [
                "Express grain, NULL-key, reconciliation, completeness and boundary checks as queries or functions with a numeric result, as grain_report and query_tests do in Step 9 of the build.",
                "Design a small fixture that contains each trap exactly once, with the expected results worked out by hand.",
                "Decide which checks run on fixtures before a release and which run on production data after every load.",
            ],
            "sections": [
                {
                    "title": "What goes wrong silently",
                    "body": (
                        "An analytical query that fails loudly, with a syntax or type error, is cheap to fix. The expensive failures return a plausible table. Most belong to five families:"
                        "\n\n"
                        "- Grain errors: more rows per key than intended, usually after a join to a table with duplicate keys, so totals inflate."
                        "\n"
                        "- NULL handling: inner joins and NOT IN drop rows with NULL keys, aggregates skip NULL values, and comparisons with NULL are never true."
                        "\n"
                        "- Missing periods: GROUP BY omits empty days or months, and averages and charts mislead."
                        "\n"
                        "- Boundaries: BETWEEN on timestamps, time zones, the first and last day of a month, a leap day."
                        "\n"
                        "- Changed semantics: a rewrite or optimisation that groups differently or treats NULL keys differently."
                        "\n\n"
                        "Each family has a check that turns it into a number that should be zero: duplicated keys, NULL keys, the difference from a control total, expected keys that are missing, rows outside the boundaries. A query passes when every number is zero, which also makes the results easy to monitor and compare over time."
                    ),
                },
                {
                    "title": "Tests as queries",
                    "body": (
                        "The most portable form of a data test is a query that must return no rows; any row it returns describes a failure. For example,"
                        "\n\n"
                        "    SELECT customer_id, COUNT(*) FROM customers GROUP BY customer_id HAVING COUNT(*) > 1"
                        "\n\n"
                        "returns the duplicated keys of a table that should have one row per customer, and"
                        "\n\n"
                        "    SELECT order_id FROM orders WHERE customer_id IS NULL"
                        "\n\n"
                        "returns the orders that an inner join to customers would lose. Reconciliation compares the query under test with a control query that is too simple to be wrong: revenue by region must add up to SUM(amount_pence) over the whole orders table, and a monthly report must contain every month of a spine."
                        "\n\n"
                        "Tests written this way run inside the database, on any data, with no extra tools. A harness, such as query_tests in Step 9 of the build, collects the counts for one query into a report with a single verdict. Tools for data pipelines offer the same kinds of checks, such as unique, not null and accepted values, as configuration, and they test the same properties."
                    ),
                },
                {
                    "title": "Fixtures and production data",
                    "body": (
                        "Two kinds of data catch different bugs. A fixture is a tiny, hand-written dataset in which each trap appears once and every correct answer is known in advance: a duplicated dimension row, a NULL key, an event at 18:30 on the last day of a month, an empty month, a customer without orders. Running a query against it before a release proves that the query handles each trap, and a failing check points straight at the cause, because the fixture is small enough to reason about by hand. The fixture in Step 9 of the build has six orders and five customer rows, and it catches four broken queries."
                        "\n\n"
                        "Production data contains traps nobody thought of. The same checks, run on the real tables after every load, catch them: a new duplicate in a dimension, a burst of NULL keys from a failing upstream system, a missing day. Those runs are monitoring rather than testing, and their results should be stored, so that the day a check started to fail can be found."
                        "\n\n"
                        "When a bug is found, add the case that exposed it to the fixture before fixing the query. The fixture then grows into a record of every way the query has failed."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: four broken queries against one fixture",
                "body": (
                    "The fixture in Step 9 of the build has five customer rows, in which customer 2 appears twice, and six orders worth 6,500 pence in total: one is a 500-pence guest order with a NULL customer, one was placed at 18:30 on 31 January, and none falls in February."
                    "\n\n"
                    "Revenue by region with an inner join returns 3 rows and a total of 8,800 pence against the control total of 6,500, a difference of +2,300 that decomposes exactly: customer 2's orders of 2,000 and 800 pence are counted twice, +2,800, and the guest order is lost, −500. The grain check passes, because each region appears once; only the reconciliation exposes the error."
                    "\n\n"
                    "January revenue with BETWEEN '2024-01-01' AND '2024-01-31' is 700 pence short of the control's 4,200, because the order at 18:30 on 31 January sorts after the string '2024-01-31'. Monthly revenue by GROUP BY reconciles with 6,500 but has no February row: 1 missing key. Customers without orders found with NOT IN number 0 instead of 1, because the guest order puts a NULL into the subquery. Each fix, a deduplicated LEFT JOIN, a half-open interval, a month spine and NOT EXISTS, passes every check."
                ),
            },
            "code": {
                "title": "Data tests as queries that must return no rows",
                "source": _CODE_TESTING,
                "explanation": "Four of the five tests fail on the fixture, and each failure row says why: customer_id 2 appears 2 times in customers, order 3 has no customer, the joined revenue is 8800 against an order total of 6500, and order 4 is a January order by the half-open definition but not by BETWEEN. The test that every order's customer exists passes with no rows, because it checks only orders that have a customer_id; the NULL key is reported by the next test.",
            },
            "practice": [
                "In Step 9 of the build notebook, add to query_tests a count of rows whose total column is negative, and add a broken query to the fixture that triggers it.",
                "Adapt the five tests from this lesson's code to the build's shop, using amount_pence instead of amount and day instead of ordered_at, run them and explain each result.",
                "Add an order at 2024-02-29 23:59:59 to the fixture in Step 9, predict which of the broken and fixed queries change their results, and check your prediction with query_tests.",
            ],
            "build_step": 9,
        },
    ],
    "references": [
        {"title": "PostgreSQL window functions tutorial", "url": "https://www.postgresql.org/docs/current/tutorial-window.html"},
        {"title": "PostgreSQL WITH queries and recursive CTEs", "url": "https://www.postgresql.org/docs/current/queries-with.html"},
        {"title": "PostgreSQL USING EXPLAIN", "url": "https://www.postgresql.org/docs/current/using-explain.html"},
        {"title": "Use The Index, Luke! (free online book)", "url": "https://use-the-index-luke.com/"},
    ],
    "capstone": None,
    "notebook_title": "Analytical SQL at scale",
    "ethical_note": (
        "Queries against production data can expose personal or commercially sensitive records, so access "
        "should follow least privilege, be logged, and return only the columns the question requires. A "
        "convenient SELECT star over a customer table is a disclosure risk even when the output is never shared."
    ),
    "from_scratch": {
        "title": "Window functions, recursion and query plans on SQLite",
        "summary": (
            "You build a small toolkit for analytical SQL on in-memory SQLite databases: Python models of window aggregates, ranking, running totals, moving averages, gaps and islands, sessions and semi and anti joins, each checked row by row against SQLite; recursive CTEs for a hierarchy with a cycle guard and for a date spine; a reader for EXPLAIN QUERY PLAN; an instruction counter that measures what an index changes; and a query test harness that ends by certifying a monthly cohort-retention report."
            "\n\n"
            "Writing each feature in Python before writing the SQL is the quickest way to learn exactly which rows a window sees, what ties and NULLs do, and why a query is slow. You need the SQL for Data Science course (SELECT, joins, GROUP BY and NULL logic) and basic Python with lists and dictionaries; everything runs with the standard library's sqlite3, NumPy and pandas."
        ),
        "notebook": {
            "path": "advanced-sql/build_from_scratch.ipynb",
            "title": "Build it from scratch: window functions, recursion and query plans on SQLite",
            "description": "A guided build in nine steps with 23 exercises, each checked against a reference solution and against SQLite itself on seeded in-memory databases. It ends with a tested cohort-retention report and runs in about six seconds.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Partition aggregates that keep every row",
                "goal": "Model an aggregate window over PARTITION BY in Python, with SQL's NULL rules, then write the window query that compares each order with its customer's average.",
                "you_write": [
                    "partition_aggregate(keys, values, func)",
                    "customer_comparison(conn)",
                ],
                "check": "SUM and MAX over customer partitions match SQLite on all 40,000 orders in 1,757 partitions, the 424 guest orders forming one of them; in the tiny shop customer 1's orders average 1,833.33 pence.",
            },
            {
                "title": "Ranking: ROW_NUMBER, RANK and DENSE_RANK",
                "goal": "Rank the values of a partition under each tie rule, check all three functions against SQLite, and write a top-N-per-customer query with a tie-breaker.",
                "you_write": [
                    "rank_values(values, method, descending)",
                    "top_n_per_customer(conn, n)",
                ],
                "check": "All three methods match SQLite on every order; 538 orders tie with an earlier order of the same customer, and filtering the rank in the same SELECT fails with 'misuse of aliased window function rn'.",
            },
            {
                "title": "Running totals and the window frame",
                "goal": "Implement running sums under ROWS and RANGE frames and a trailing moving average, and see what a WHERE filter does to month-to-date shares.",
                "you_write": [
                    "running_total(order_values, amounts, frame)",
                    "moving_average(values, preceding)",
                ],
                "check": "Both frames match SQLite on the 652 January orders (the first order of the year gets 3,521 under ROWS and 26,356 under RANGE); the 7-day average matches on all 366 days; 29 March is 92.6% of March, or 29.2% when the filter runs first.",
            },
            {
                "title": "Recursive CTEs: hierarchies and date spines",
                "goal": "Walk an organisation chart in Python and in SQL with a delimited-path guard that survives a cycle, and generate a date spine that keeps days without orders.",
                "you_write": [
                    "walk_hierarchy(manager_of, root)",
                    "org_chart_sql(conn, root)",
                    "daily_revenue_sql(conn, start, end)",
                ],
                "check": "An unguarded walk of the cyclic chart visits Ada 3 times in 30 rows; guarded walks agree in SQL and Python from all 12 roots; Ada's organisation costs 919,000; the spine returns 7 days with zeros on 3, 5 and 7 January, where GROUP BY returns 4 rows.",
            },
            {
                "title": "Gaps and islands, and sessions",
                "goal": "Find streaks of consecutive active days with the date-minus-row-number identity and number sessions by inactivity gaps, in Python and in SQL.",
                "you_write": [
                    "islands(days)",
                    "login_streaks_sql(conn)",
                    "sessionise(timestamps, gap)",
                ],
                "check": "456 streaks for 40 users, identical in Python and SQL (9,263 without DISTINCT); 3,412 sessions in 12,631 events, of which fixed 30-minute buckets would split 1,219.",
            },
            {
                "title": "Semi joins, anti joins and the NOT IN trap",
                "goal": "Model EXISTS, NOT EXISTS and NOT IN with three-valued logic, and compare seven spellings of two existence questions on the shop.",
                "you_write": [
                    "semi_join(left, right_keys)",
                    "anti_join(left, right_keys)",
                    "not_in_filter(left, right_keys)",
                ],
                "check": "EXISTS and IN find 1,756 customers with orders while the plain JOIN returns 39,576 rows; NOT EXISTS finds 244 customers without orders, and NOT IN finds 0 because 424 orders have a NULL customer_id.",
            },
            {
                "title": "Reading EXPLAIN QUERY PLAN",
                "goal": "Rebuild the plan tree from (id, parent, notused, detail) rows, and summarise scans, searches, sorts and automatic indexes in a way that works across SQLite versions.",
                "you_write": [
                    "plan_tree(plan_rows)",
                    "plan_summary(plan_rows)",
                ],
                "check": "Both pass on hand-written plans in the old and new wording; on the shop, the correlated subquery shows SCAN p nested under CORRELATED SCALAR SUBQUERY 1, and the LEFT JOIN anti join uses an automatic index that NOT EXISTS does not.",
            },
            {
                "title": "Measuring what an index changes",
                "goal": "Count virtual-machine instructions with a progress handler and run before-and-after index experiments, each on a fresh database.",
                "you_write": [
                    "vm_steps(conn, sql, params)",
                    "compare_index(make_db, sql, params, index_sql)",
                ],
                "check": "A customer lookup falls from 120,063 to 144 instructions with an index (834 times fewer); a day-only filter stays at 120,211 with a (customer_id, day) index; copying 3,000 rows costs 60,016 instructions without secondary indexes and 99,019 with three.",
            },
            {
                "title": "A query test harness",
                "goal": "Turn grain, NULL-key, reconciliation and completeness checks into one report, and run it on a fixture with four broken queries and their fixes.",
                "you_write": [
                    "grain_report(rows, key_positions)",
                    "query_tests(conn, sql, key_positions, total_position, control_total, expected_keys)",
                ],
                "check": "Revenue by region through an inner join is 2,300 pence above the 6,500 control, BETWEEN loses 700 pence of January, GROUP BY misses February and NOT IN finds 0 of 1 customers without orders; all four fixes pass.",
            },
        ],
        "outcome": "The integration section builds a 78-cell monthly cohort-retention report that agrees with pandas on every cell and passes the harness (cohort sizes reconcile with 1,756 customers and activity with 7,877 customer-months); the January cohort of 125 customers keeps 92.8% in its second month, and the same query and tests pass again on a fresh seed.",
    },
}

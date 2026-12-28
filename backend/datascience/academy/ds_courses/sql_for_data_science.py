"""Course 9: SQL for Data Science.

See ``datascience.academy.ml_courses`` for the detailed lesson format and
``from_scratch`` builds. The code snippets below are shown in the lessons and
executed by the tests, so they must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_GRAIN = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT)")
db.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers, amount INTEGER)")
db.executemany("INSERT INTO customers VALUES (?, ?, ?)", [(1, "Ana", "Lisbon"), (2, "Ben", "Porto"), (3, "Chloe", "Lisbon"), (8, "Hana", None)])
db.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(101, 1, 120), (102, 1, 35), (103, 2, 80), (105, 3, 210), (106, 3, 45), (110, None, 25)])

# The grain: how many rows, and how many distinct values of each candidate key?
for table, column in [("customers", "customer_id"), ("orders", "order_id"), ("orders", "customer_id")]:
    rows, distinct, nulls = db.execute(f"SELECT COUNT(*), COUNT(DISTINCT {column}), SUM({column} IS NULL) FROM {table}").fetchone()
    verdict = "a key" if rows == distinct and nulls == 0 else "not a key"
    print(f"{table}.{column}: {rows} rows, {distinct} distinct, {nulls} NULL -> {verdict}")
print("repeated customer ids in orders:", db.execute(
    "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) > 1").fetchall())

try:                                    # the primary key refuses a duplicate ...
    db.execute("INSERT INTO customers VALUES (1, 'Another Ana', 'Faro')")
except sqlite3.IntegrityError as error:
    print("duplicate customer_id 1:", error)

db.execute("INSERT INTO orders VALUES (201, 99, 10)")   # ... but foreign keys are only checked when switched on
print("order for missing customer 99 accepted while foreign_keys =", db.execute("PRAGMA foreign_keys").fetchone()[0])
db.commit()                             # the pragma does nothing inside an open transaction
db.execute("PRAGMA foreign_keys = ON")
try:
    db.execute("INSERT INTO orders VALUES (202, 99, 10)")
except sqlite3.IntegrityError as error:
    print("with foreign_keys = 1:", error)
'''

_CODE_WHERE = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

conditions = {
    "as written": "status = 'paid' OR status = 'pending' AND amount > 100",
    "how SQL reads it": "status = 'paid' OR (status = 'pending' AND amount > 100)",
    "as intended": "(status = 'paid' OR status = 'pending') AND amount > 100",
    "amount != 60": "amount != 60",
    "amount != 60 OR IS NULL": "amount != 60 OR amount IS NULL",
    "NOT (amount = 60)": "NOT (amount = 60)",
}
for label, condition in conditions.items():
    ids = [row[0] for row in db.execute(f"SELECT order_id FROM orders WHERE {condition} ORDER BY order_id")]
    print(f"{label:24} {len(ids):2} rows: {ids}")
'''

_CODE_ORDER = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

queries = {
    "top 4 by amount, tie-breaker": "ORDER BY amount DESC, order_id LIMIT 4",
    "ascending: NULL comes first": "ORDER BY amount, order_id LIMIT 3",
    "ascending, NULLS LAST": "ORDER BY amount NULLS LAST, order_id LIMIT 3",
    "descending: NULL comes last": "ORDER BY amount DESC, order_id LIMIT 2 OFFSET 10",
    "page 2, five per page": "ORDER BY amount DESC, order_id LIMIT 5 OFFSET 5",
}
for label, clause in queries.items():
    print(f"{label:30}", db.execute(f"SELECT order_id, amount FROM orders {clause}").fetchall())

# The 4th place has a tie: which orders could a 'top 4' without a tie-breaker return?
fourth = db.execute("SELECT amount FROM orders ORDER BY amount DESC LIMIT 1 OFFSET 3").fetchone()[0]
tied = [row[0] for row in db.execute("SELECT order_id FROM orders WHERE amount = ? ORDER BY order_id", (fourth,))]
print(f"amount in 4th place: {fourth}; orders with that amount: {tied}")

# Python's sort is stable, so sorting by the last key first gives a multi-key order
rows = db.execute("SELECT order_id, status, amount FROM orders WHERE amount IS NOT NULL").fetchall()
rows.sort(key=lambda row: row[2], reverse=True)      # second key: amount, descending
rows.sort(key=lambda row: row[1])                    # first key: status, ascending
print("by status, then amount DESC:", [row[0] for row in rows])
print("SQLite agrees:", [row[0] for row in rows] == [r[0] for r in db.execute(
    "SELECT order_id FROM orders WHERE amount IS NOT NULL ORDER BY status, amount DESC, order_id")])
'''

_CODE_AGGREGATES = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

print("COUNT(*), COUNT(amount), SUM, AVG, MIN, MAX:", db.execute(
    "SELECT COUNT(*), COUNT(amount), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM orders").fetchone())
groups = db.execute("SELECT status, COUNT(amount), SUM(amount), AVG(amount) FROM orders GROUP BY status").fetchall()
for status, n, total, mean in groups:
    print(f"  {status:9} n = {n}  sum = {total:3}  mean = {mean}")
mean_of_means = sum(mean for _, _, _, mean in groups) / len(groups)
weighted = sum(total for _, _, total, _ in groups) / sum(n for _, n, _, _ in groups)
print("mean of the group means:", mean_of_means)
print("sum of sums / sum of counts:", weighted)
print("SUM / COUNT(*) treats NULL as 0:", db.execute("SELECT ROUND(SUM(amount) * 1.0 / COUNT(*), 4) FROM orders").fetchone()[0])
print("no matching rows -> COUNT, SUM, TOTAL:", db.execute(
    "SELECT COUNT(*), SUM(amount), TOTAL(amount) FROM orders WHERE amount > 1000").fetchone())
print("integer division 7 / 2 and 7 / 2.0:", db.execute("SELECT 7 / 2, 7 / 2.0").fetchone())
'''

_CODE_GROUPS = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id, name, city)")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO customers VALUES (?, ?, ?)", [(1, "Ana", "Lisbon"), (2, "Ben", "Porto"),
    (3, "Chloe", "Lisbon"), (4, "Dev", None), (5, "Eva", "Faro"), (6, "Femi", "Porto"), (7, "Gus", "Lisbon"), (8, "Hana", None)])
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

print("customers per city (NULLs form one group):",
      db.execute("SELECT city, COUNT(*) FROM customers GROUP BY city ORDER BY city").fetchall())
# WHERE filters rows before grouping; HAVING filters groups after the aggregates exist
print("paid total per customer:", db.execute(
    "SELECT customer_id, SUM(amount) FROM orders WHERE status = 'paid' GROUP BY customer_id ORDER BY customer_id").fetchall())
print("... HAVING SUM(amount) > 100:", db.execute("""SELECT customer_id, SUM(amount) AS total FROM orders
    WHERE status = 'paid' GROUP BY customer_id HAVING SUM(amount) > 100 ORDER BY total DESC""").fetchall())
print("all statuses, HAVING SUM(amount) > 100:", db.execute("""SELECT customer_id, SUM(amount) AS total FROM orders
    GROUP BY customer_id HAVING SUM(amount) > 100 ORDER BY total DESC""").fetchall())
print("customers with 2 or more orders:", db.execute(
    "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) >= 2 ORDER BY customer_id").fetchall())
# SQLite accepts a bare column; PostgreSQL would reject this query
print("bare column 'name':", db.execute("SELECT city, name, COUNT(*) FROM customers GROUP BY city ORDER BY city").fetchall())
'''

_CODE_JOINS = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id, name)")
db.execute("CREATE TABLE orders (order_id, customer_id, amount)")
db.execute("CREATE TABLE payments (order_id, paid)")
db.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Ana"), (2, "Ben"), (3, "Chloe"), (8, "Hana")])
db.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(101, 1, 120), (102, 1, 35), (103, 2, 80), (105, 3, 210), (110, None, 25)])
db.executemany("INSERT INTO payments VALUES (?, ?)", [(101, 120), (102, 35), (103, 80), (105, 100), (105, 110), (110, 25)])

def count(sql):
    return db.execute(sql).fetchone()[0]

base = "FROM customers c {} JOIN orders o ON o.customer_id = c.customer_id"
print("inner join rows:", count("SELECT COUNT(*) " + base.format("")))
print("left join rows: ", count("SELECT COUNT(*) " + base.format("LEFT")))
print("customers without orders:", db.execute("SELECT c.name " + base.format("LEFT") + " WHERE o.order_id IS NULL").fetchall())
# A filter on the right table: in ON it keeps every customer, in WHERE it removes the unmatched ones
print("LEFT JOIN ... ON ... AND o.amount > 100:", count(
    "SELECT COUNT(*) FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.amount > 100"))
print("LEFT JOIN ... WHERE o.amount > 100:     ", count("SELECT COUNT(*) " + base.format("LEFT") + " WHERE o.amount > 100"))

# Fan-out: order 105 was paid in two instalments, so joining payments repeats it
print("revenue from orders alone:     ", count("SELECT SUM(amount) FROM orders"))
print("revenue after joining payments:", count("SELECT SUM(o.amount) FROM orders o JOIN payments p ON p.order_id = o.order_id"))
print("rows of orders vs rows after the join:", count("SELECT COUNT(*) FROM orders"),
      count("SELECT COUNT(*) FROM orders o JOIN payments p ON p.order_id = o.order_id"))
print("fix: aggregate payments first:", count("""SELECT SUM(o.amount) FROM orders o JOIN
    (SELECT order_id, SUM(paid) AS paid FROM payments GROUP BY order_id) p ON p.order_id = o.order_id"""))
'''

_CODE_SUBQUERIES = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id, name)")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Ana"), (2, "Ben"), (3, "Chloe"), (4, "Dev"),
    (5, "Eva"), (6, "Femi"), (7, "Gus"), (8, "Hana")])
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

def ask(label, sql):
    print(f"{label:38}", db.execute(sql).fetchall())

ask("orders above the average amount", "SELECT order_id, amount FROM orders WHERE amount > (SELECT AVG(amount) FROM orders) ORDER BY order_id")
ask("customers with a paid order (IN)", "SELECT name FROM customers WHERE customer_id IN (SELECT customer_id FROM orders WHERE status = 'paid')")
ask("customers with no order (NOT IN)", "SELECT name FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM orders)")
ask("customers with no order (NOT EXISTS)", """SELECT name FROM customers c
    WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)""")
ask("derived table: paid totals above 100", """SELECT customer_id, total FROM
    (SELECT customer_id, SUM(amount) AS total FROM orders WHERE status = 'paid' GROUP BY customer_id)
    WHERE total > 100 ORDER BY total DESC""")
ask("scalar subquery with two rows (SQLite)", "SELECT (SELECT order_id FROM orders WHERE status = 'pending' ORDER BY order_id)")
'''

_CODE_CTE = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, order_date, amount, status)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, "2024-03-02", 120, "paid"), (102, "2024-04-11", 35, "paid"), (103, "2024-03-15", 80, "refunded"),
    (104, "2024-03-20", None, "pending"), (105, "2024-05-01", 210, "paid"), (106, "2024-06-12", 45, "paid"),
    (107, "2024-04-08", 60, "paid"), (108, "2024-04-22", 15, "cancelled"), (109, "2024-05-30", 80, "paid"),
    (110, "2024-06-01", 25, "paid"), (111, "2024-06-15", 150, "paid"), (112, "2024-06-20", 60, "pending")])

query = """
WITH RECURSIVE months(month_start) AS (
    SELECT '2024-01-01'                                   -- anchor: the first month
    UNION ALL
    SELECT date(month_start, '+1 month') FROM months      -- recursive step
    WHERE month_start < '2024-06-01'                      -- stop after June
),
paid AS (
    SELECT strftime('%Y-%m', order_date) AS month, amount FROM orders WHERE status = 'paid'
)
SELECT strftime('%Y-%m', m.month_start) AS month, COUNT(p.amount) AS orders, COALESCE(SUM(p.amount), 0) AS revenue
FROM months m LEFT JOIN paid p ON p.month = strftime('%Y-%m', m.month_start)
GROUP BY m.month_start ORDER BY m.month_start
"""
for row in db.execute(query):
    print(row)
print("months in the calendar:", db.execute("""WITH RECURSIVE months(month_start) AS (SELECT '2024-01-01' UNION ALL
    SELECT date(month_start, '+1 month') FROM months WHERE month_start < '2024-06-01') SELECT COUNT(*) FROM months""").fetchone()[0])
print("paid revenue without the calendar:", db.execute(
    "SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) FROM orders WHERE status = 'paid' GROUP BY month").fetchall())
'''

_CODE_CASE = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

bands = {
    "narrow first": "CASE WHEN amount < 50 THEN 'small' WHEN amount < 100 THEN 'medium' ELSE 'large' END",
    "broad first": "CASE WHEN amount < 100 THEN 'medium' WHEN amount < 50 THEN 'small' ELSE 'large' END",
    "NULL handled": "CASE WHEN amount IS NULL THEN 'unknown' WHEN amount < 50 THEN 'small' "
                    "WHEN amount < 100 THEN 'medium' ELSE 'large' END",
}
for label, case in bands.items():
    print(f"{label:13}", db.execute(f"SELECT {case} AS band, COUNT(*) FROM orders GROUP BY band ORDER BY band").fetchall())

# Conditional aggregation: one row per customer, one column per status
pivot = db.execute("""SELECT customer_id,
       SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END) AS paid,
       COUNT(CASE WHEN status = 'pending' THEN 1 END)         AS pending_orders,
       COUNT(*)                                               AS orders
FROM orders WHERE customer_id IS NOT NULL GROUP BY customer_id ORDER BY customer_id""").fetchall()
for row in pivot:
    print(row)
print("simple CASE never matches NULL:", db.execute(
    "SELECT CASE amount WHEN NULL THEN 'missing' ELSE 'other' END FROM orders WHERE order_id = 104").fetchone()[0])
'''

_CODE_DATES = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id, signup_date)")
db.execute("CREATE TABLE orders (order_id, customer_id, order_date, amount)")
db.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "2024-01-15"), (2, "2024-02-03"), (3, "2024-02-20"), (4, "2024-03-11")])
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [(101, 1, "2024-03-02", 120), (102, 1, "2024-04-11", 35),
    (103, 2, "2024-03-15", 80), (105, 3, "2024-05-01", 210), (107, 4, "2024-04-08", 60)])

print("month buckets:", db.execute("""SELECT strftime('%Y-%m', order_date) AS month, COUNT(*), SUM(amount)
    FROM orders GROUP BY month ORDER BY month""").fetchall())
print("start of month:", db.execute("SELECT date('2024-03-20', 'start of month')").fetchone()[0])
print("text order:", db.execute(
    "SELECT d FROM (SELECT '2024-9-01' AS d UNION ALL SELECT '2024-10-01' UNION ALL SELECT '2024-03-02') ORDER BY d").fetchall())
print("strftime of a non-ISO text:", db.execute("SELECT strftime('%Y-%m', '2024-9-01')").fetchone()[0])
# Days from signup to first order: julianday turns a date into a number of days
for row in db.execute("""SELECT c.customer_id, c.signup_date, MIN(o.order_date),
           julianday(MIN(o.order_date)) - julianday(c.signup_date) AS days
    FROM customers c JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.customer_id ORDER BY c.customer_id"""):
    print(row)
# Half-open ranges include every moment of the last day, even with a time part
print("orders in April 2024:", db.execute("""SELECT COUNT(*) FROM orders
    WHERE order_date >= '2024-04-01' AND order_date < '2024-05-01'""").fetchone()[0])
print("'2024-04-30 18:00' <= '2024-04-30' is", bool(db.execute("SELECT '2024-04-30 18:00' <= '2024-04-30'").fetchone()[0]))
'''

_CODE_NULLS = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (order_id, amount)")
db.executemany("INSERT INTO orders VALUES (?, ?)", [(101, 120), (102, 35), (103, 80), (104, None), (105, 210), (106, 45),
    (107, 60), (108, 15), (109, 80), (110, 25), (111, 150), (112, 60)])

name = {1: "TRUE", 0: "FALSE", None: "UNKNOWN"}
print("a        b        a AND b  a OR b   NOT a")
for a in (1, 0, None):
    for b in (1, 0, None):
        lit = {1: "1", 0: "0", None: "NULL"}
        result = db.execute(f"SELECT {lit[a]} AND {lit[b]}, {lit[a]} OR {lit[b]}, NOT {lit[a]}").fetchone()
        print("  ".join(f"{name[v]:7}" for v in (a, b) + result))

print("NULL = NULL:", db.execute("SELECT NULL = NULL").fetchone()[0], "| NULL IS NULL:", db.execute("SELECT NULL IS NULL").fetchone()[0])
print("AVG(amount):", db.execute("SELECT AVG(amount) FROM orders").fetchone()[0],
      "| AVG(COALESCE(amount, 0)):", round(db.execute("SELECT AVG(COALESCE(amount, 0)) FROM orders").fetchone()[0], 4))
print("rows with amount != 60:", db.execute("SELECT COUNT(*) FROM orders WHERE amount != 60").fetchone()[0],
      "| amount IS NOT 60:", db.execute("SELECT COUNT(*) FROM orders WHERE amount IS NOT 60").fetchone()[0])
print("10.0 / 0, then with NULLIF:", db.execute("SELECT 10.0 / 0, 10.0 / NULLIF(0, 0), 10.0 / NULLIF(4, 0)").fetchone())
'''

_CODE_FULL_QUERY = '''import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (customer_id, name, city)")
db.execute("CREATE TABLE orders (order_id, customer_id, amount, status)")
db.executemany("INSERT INTO customers VALUES (?, ?, ?)", [(1, "Ana", "Lisbon"), (2, "Ben", "Porto"),
    (3, "Chloe", "Lisbon"), (4, "Dev", None), (5, "Eva", "Faro"), (6, "Femi", "Porto"), (7, "Gus", "Lisbon"), (8, "Hana", None)])
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (101, 1, 120, "paid"), (102, 1, 35, "paid"), (103, 2, 80, "refunded"), (104, 3, None, "pending"),
    (105, 3, 210, "paid"), (106, 3, 45, "paid"), (107, 4, 60, "paid"), (108, 5, 15, "cancelled"),
    (109, 6, 80, "paid"), (110, None, 25, "paid"), (111, 7, 150, "paid"), (112, 2, 60, "pending")])

# Question: paid revenue and paying customers per city, for every city with at least one customer
report = db.execute("""
WITH paid AS (SELECT customer_id, amount FROM orders WHERE status = 'paid' AND customer_id IS NOT NULL),
     per_customer AS (SELECT customer_id, SUM(amount) AS revenue FROM paid GROUP BY customer_id)
SELECT COALESCE(c.city, '(unknown)') AS city, COUNT(*) AS customers,
       COUNT(p.customer_id) AS paying, COALESCE(SUM(p.revenue), 0) AS revenue
FROM customers c LEFT JOIN per_customer p ON p.customer_id = c.customer_id
GROUP BY c.city ORDER BY revenue DESC, city""").fetchall()
for row in report:
    print(row)
# Sanity checks: the report must reconcile with simpler queries
print("customers:", sum(r[1] for r in report), "vs", db.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
print("revenue:  ", sum(r[3] for r in report), "vs", db.execute(
    "SELECT SUM(amount) FROM orders WHERE status = 'paid' AND customer_id IS NOT NULL").fetchone()[0],
    "(guest orders excluded:", db.execute("SELECT SUM(amount) FROM orders WHERE status = 'paid' AND customer_id IS NULL").fetchone()[0], ")")
print("alias in WHERE accepted by SQLite:", db.execute("SELECT amount * 2 AS doubled FROM orders WHERE doubled > 300").fetchall())
'''

SPEC = {
    "number": 9,
    "id": "sql-for-data-science",
    "title": "SQL for Data Science",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": "SQL is the language of data that lives in a database, and most organisational analysis starts with a query. This course builds from single-table retrieval to joins, subqueries and common table expressions, with attention to the logical order in which a query is evaluated.",
    "prerequisites": [
        "None; no prior SQL or programming experience required.",
        "Comfort reading a table and performing basic arithmetic.",
    ],
    "prerequisite_courses": [],
    "outcomes": [
        "Write SELECT queries that filter, sort and aggregate correctly",
        "Choose the join type that preserves the rows a question requires",
        "Break a complex question into subqueries and named CTEs",
        "Explain how NULLs and evaluation order change a result",
    ],
    "lesson_topics": [
        # ── 1 ─────────────────────────────────────────────────────────────────────
        {
            "title": "The relational model",
            "definition": "The relational model represents data as relations of rows and columns, with keys identifying rows and foreign keys linking relations.",
            "application": "Knowing which column is the primary key tells you what one row means before you count or join anything.",
            "pitfall": "Assuming a table has one row per customer when it has one row per order makes every later aggregate wrong.",
            "objectives": [
                "State the grain of a table (one row per what) and name its primary key and its foreign keys.",
                "Test whether a set of columns is a key by checking for repeated values and NULLs, as is_key does in Step 1 of the build.",
                "Predict from the grain of two tables how many rows a count or a join will return, and check the prediction with a query.",
            ],
            "sections": [
                {
                    "title": "Relations, rows and grain",
                    "body": (
                        "A relation is a named list of columns together with a collection of rows. Each column holds one kind of value, such as an integer, a piece of text or a date, and each row has exactly one value per column, which may be NULL when the value is missing. Two properties surprise people who come from spreadsheets. The rows have no order: a table is not a list, and any order you see is an accident of storage unless a query asks for one. And in SQL, unlike in the mathematical model, a table may hold the same row twice, so a result is a bag (a multiset) of rows rather than a set."
                        "\n\n"
                        "The grain of a table is what one row stands for: one customer, one order, one line of an order, one daily reading per sensor. The grain is the single most useful fact about a table, because every count and every average is a statement about rows. COUNT(*) on an orders table counts orders; to count the customers who ordered you need COUNT(DISTINCT customer_id). When the documentation does not state the grain, establish it from the data before writing any analysis, with the key test described next."
                    ),
                },
                {
                    "title": "Keys: what makes a row unique",
                    "body": (
                        "A candidate key is a set of columns whose values differ in every row and are never NULL. One candidate key is chosen as the primary key and becomes the official way to refer to a row. A key can be a single column, such as order_id, or several columns together, such as (order_id, line_number) in a table of order lines, where neither column is unique on its own. Natural keys come from the world, such as an ISBN or a country code; surrogate keys are arbitrary integers assigned by the database, and because they never need to change, most tables use them."
                        "\n\n"
                        "A key is a constraint, not only a description. Once a column is declared PRIMARY KEY, the database refuses a second row with the same value, as the code below shows with SQLite's 'UNIQUE constraint failed' error. Two SQLite details are worth knowing. A column declared INTEGER PRIMARY KEY becomes another name for the row's internal rowid. And a PRIMARY KEY column of any other type still accepts NULLs unless it is also declared NOT NULL, so declare both."
                        "\n\n"
                        "Checking a key on data you did not create needs no constraint at all: count the rows, the distinct values and the NULLs. For a key, the first two numbers are equal and the third is zero."
                    ),
                },
                {
                    "title": "Foreign keys and how relations link",
                    "body": (
                        "A foreign key is a column, or a set of columns, whose values must appear as a key of another table. In the shop used throughout this course, orders.customer_id refers to customers.customer_id. The relationship is one-to-many: one customer, many orders. The foreign key always sits on the many side, and the grain tells you which side that is. A many-to-many relationship, such as students and courses, needs a third table with one row per pair, whose key is the pair of foreign keys."
                        "\n\n"
                        "Referential integrity means that every non-NULL foreign key value has a partner. A NULL foreign key is allowed and means 'no partner', like the guest order in the build's shop data. Databases can enforce integrity, but do not assume that they do: SQLite checks foreign keys only after PRAGMA foreign_keys = ON has been run on the connection, and the code below inserts an order for a customer who does not exist without complaint until the pragma is set."
                        "\n\n"
                        "Orphaned rows, whose foreign key points nowhere, are common in exported data, and they vanish silently from inner joins. Counting them, with a left join and a test for NULL, belongs in the first look at any new pair of tables."
                    ),
                },
                {
                    "title": "Why data is split into tables",
                    "body": (
                        "It would be simpler to keep one wide table with the customer's name and city repeated on every order. Relational design avoids this for a practical reason: a fact stored in several places can be changed in one place and not in the others. If Chloe moves from Lisbon to Porto and her city is written on each of her three orders, an update that misses one leaves the data contradicting itself. Storing each fact once, in the table whose grain it belongs to, and linking the tables by keys, is the idea behind normalisation."
                        "\n\n"
                        "The price is that analysis must put the facts back together with joins, and every join is a chance to change the grain by accident. Hence the order of work in this course: establish the grain and the keys of each table, predict the grain of the result, write the query, and check the row count of the result against the prediction."
                        "\n\n"
                        "Analytical databases sometimes store wide, pre-joined tables on purpose, because they are read far more often than they are updated. The same checks apply to them, since the grain of a wide table is still one row per something."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what one row of orders means",
                "body": (
                    "The shop in the build notebook has 8 customers and 12 orders. Suppose the question is how many customers have ordered. COUNT(*) on orders gives 12, which counts orders. COUNT(customer_id) gives 11, because it skips the guest order, whose customer_id is NULL. COUNT(DISTINCT customer_id) gives 7, the number that answers the question."
                    "\n\n"
                    "The orders per customer explain the gaps: Chloe (customer 3) has 3 orders, Ana (1) and Ben (2) have 2 each, customers 4 to 7 have one each, and Hana (8) has none. The 11 orders with a known customer therefore come from 7 customers, and 1 of the 8 customers has never ordered."
                    "\n\n"
                    "Now join the tables on customer_id. Because customer_id is a key of customers, each order matches at most one customer, so the inner join has one row per matched order: 11 rows, covering 7 distinct customers. Had you joined first and then used COUNT(*) to count customers, the answer would have been 11, not 7. Writing down the grain of every input and of the result before running the query turns that kind of mistake into a contradiction you notice."
                ),
            },
            "code": {
                "title": "Checking keys and foreign keys in SQLite",
                "source": _CODE_GRAIN,
                "explanation": "In this smaller copy of the shop, customers.customer_id and orders.order_id pass the key test with 4 rows, 4 distinct values and 0 NULLs, and 6, 6 and 0. orders.customer_id fails, with 3 distinct values and 1 NULL among 6 rows, and customers 1 and 3 each appear twice. The primary key rejects a second customer 1 with 'UNIQUE constraint failed', but an order for the missing customer 99 is accepted while foreign_keys is 0; after the pragma the same insert fails with 'FOREIGN KEY constraint failed'. The commit comes first because the pragma has no effect inside an open transaction.",
            },
            "practice": [
                "In Step 1 of the build notebook, use is_key to test whether (customer_id, order_date) is a key of orders, and explain the answer from the rows.",
                "For a table of order lines with columns order_id, line_number, product_id and quantity, name the grain, the primary key and the foreign keys, and say what COUNT(*) and COUNT(DISTINCT order_id) each measure.",
                "Load the build's shop tables with load_sqlite and write a query that lists every order whose customer_id has no partner in customers, NULLs included, with a LEFT JOIN and an IS NULL test.",
                "Describe a design in which a customer's city is stored on every order, and give one update that would leave the data contradicting itself.",
            ],
            "build_step": 1,
        },
        # ── 2 ─────────────────────────────────────────────────────────────────────
        {
            "title": "SELECT and WHERE",
            "definition": "SELECT chooses columns and WHERE keeps the rows for which a condition evaluates to true.",
            "application": "Projecting only the needed columns and filtering early reduces the data the database must process.",
            "pitfall": "Combining AND and OR without parentheses lets AND bind first and returns rows the question did not intend.",
            "objectives": [
                "Write a SELECT that keeps only the needed columns and a WHERE that keeps exactly the rows a question describes.",
                "Predict how NOT, AND and OR group without parentheses, and add the parentheses that state the intended meaning.",
                "Explain why WHERE keeps only the rows whose condition is TRUE, as where does in Step 3 of the build, and what that means for rows with NULLs.",
            ],
            "sections": [
                {
                    "title": "How a WHERE clause is evaluated",
                    "body": (
                        "Conceptually, a database evaluates WHERE one row at a time. For each row of the table named in FROM it substitutes the row's values into the condition and computes the result. If the result is TRUE the row is kept; if it is FALSE or UNKNOWN the row is dropped. That is all selection does: it never changes a row, it only decides whether the row goes on to the next stage of the query."
                        "\n\n"
                        "SELECT then performs projection: it keeps the listed columns, in the listed order, and can compute new ones, such as amount * 1.23 AS amount_with_tax. Projection does not remove duplicate rows. SELECT DISTINCT does, and it is a separate, more expensive operation, because rows must be compared with each other."
                        "\n\n"
                        "The word conceptually matters. A real database may evaluate the condition in any way that produces the same result: it may use an index to find the matching rows without looking at the others, or test the cheapest part of an AND first. You can always reason about a query as if it ran row by row, which is exactly what the build's where function does with a Python predicate."
                    ),
                },
                {
                    "title": "Precedence: NOT, then AND, then OR",
                    "body": (
                        "A condition combines comparisons with NOT, AND and OR, and SQL groups them by a fixed precedence, just as multiplication binds more tightly than addition in arithmetic. NOT applies first, to the comparison right after it; then AND; then OR:"
                        "\n\n"
                        "    a OR b AND c    means    a OR (b AND c)"
                        "\n"
                        "    NOT a AND b     means    (NOT a) AND b"
                        "\n\n"
                        "The grouping matters whenever AND and OR are mixed. To a person, status = 'paid' OR status = 'pending' AND amount > 100 reads like 'paid or pending orders over 100', but the database reads it as 'every paid order, plus the pending orders over 100'. On the shop data the first reading returns 3 orders and the second 8, and the database runs the second without any warning."
                        "\n\n"
                        "The defence is mechanical: whenever a condition mixes AND and OR, write the parentheses, even where they are not needed. For alternatives on one column, IN is clearer and avoids the problem altogether: status IN ('paid', 'pending') AND amount > 100. Step 8 of the build shows how a parser implements the precedence, by splitting a condition at OR before it splits at AND."
                    ),
                },
                {
                    "title": "Comparisons, ranges and patterns",
                    "body": (
                        "Comparisons work on numbers, on text, and on dates stored as ISO text. Equality is =, inequality is != or <>, and the order comparisons are <, <=, > and >=. Three shorthands are worth knowing. x BETWEEN 10 AND 20 means x >= 10 AND x <= 20, so both ends are included. x IN (1, 2, 3) means x = 1 OR x = 2 OR x = 3. And LIKE matches text against a pattern in which % stands for any run of characters and _ for exactly one, so name LIKE 'Ch%' finds Chloe."
                        "\n\n"
                        "By default, text is compared character by character using the characters' codes, so in SQLite 'Zebra' < 'apple' is true: every upper-case ASCII letter comes before every lower-case one. LIKE, by contrast, ignores the case of ASCII letters in SQLite, while in PostgreSQL it is case-sensitive and ILIKE is the case-insensitive version. When case matters, normalise it explicitly, for example with LOWER(name) = 'chloe', rather than relying on a database's defaults."
                        "\n\n"
                        "Every comparison with a NULL is UNKNOWN, including NULL = NULL, so WHERE amount = NULL keeps no rows at all; the test for a missing value is amount IS NULL. Lesson 11 shows what this does to != and NOT."
                    ),
                },
                {
                    "title": "Selecting few columns and filtering early",
                    "body": (
                        "Projecting only the needed columns and filtering early reduce the work a database does, and it helps to know where the saving comes from. Every selected column must be read, carried through the rest of the query and sent to the client, so SELECT * on a wide table moves data that nobody looks at. It also ties the query to the table's current list of columns, which can change. Naming the columns is cheaper and documents the query."
                        "\n\n"
                        "A WHERE clause reduces the rows that later stages, such as joins, grouping and sorting, must handle. Whether it also reduces the rows the database reads depends on indexes. With an index on order_date, a filter such as order_date >= '2024-06-01' can jump straight to the matching rows; without one, the database still scans the whole table and tests every row, and the saving begins only after the scan."
                        "\n\n"
                        "Write conditions on the plain column where you can. order_date >= '2024-06-01' can use an index on order_date, whereas a condition on a computed value, such as strftime('%Y', order_date) = '2024', generally cannot, unless an index was built on that very expression. Indexes and query plans are the subject of the Advanced SQL course."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one filter, two readings",
                "body": (
                    "The question is 'which paid or pending orders are above 100?', and the first draft is WHERE status = 'paid' OR status = 'pending' AND amount > 100. Evaluate it by hand on two rows. Order 102 is paid, with amount 35: status = 'paid' is TRUE, and TRUE OR anything is TRUE, so the row is kept although 35 is not above 100. Order 112 is pending, with amount 60: status = 'paid' is FALSE, and the AND part is TRUE AND FALSE, which is FALSE, so the row is dropped."
                    "\n\n"
                    "On all 12 orders the draft keeps 8 rows, 101, 102, 105, 106, 107, 109, 110 and 111, which are exactly the eight paid orders, whatever their amounts. No pending order is above 100, so the pending branch adds nothing. With parentheses, (status = 'paid' OR status = 'pending') AND amount > 100, order 102 now gives TRUE AND FALSE, which is FALSE, and only 3 rows remain: 101 (120), 105 (210) and 111 (150)."
                    "\n\n"
                    "The draft was not rejected, returned a plausible number of rows, and every row in it is a genuine order. The only protection is to know the precedence rule, to write the parentheses, and to look at a few rows of the result before trusting its count."
                ),
            },
            "code": {
                "title": "AND, OR, NOT and NULL in a WHERE clause",
                "source": _CODE_WHERE,
                "explanation": "The first two conditions return the same 8 orders, which shows how SQL groups the unparenthesised filter: AND first, then OR. With parentheses the result is the 3 orders 101, 105 and 111. The last three lines show NULL at work: amount != 60 keeps 9 rows, not 10, because order 104 has no amount and the comparison is UNKNOWN; adding OR amount IS NULL brings it back, while NOT (amount = 60) also keeps only 9, because NOT UNKNOWN is still UNKNOWN.",
            },
            "practice": [
                "In Step 3 of the build notebook, write a predicate for where that keeps the orders that are not paid and have an amount of at least 50, and check the count against SQLite with sqlite_rows.",
                "Rewrite status = 'paid' OR status = 'pending' AND amount > 100 with IN so that it states the intended meaning, and confirm that it returns orders 101, 105 and 111.",
                "Predict, then check, how many shop customers satisfy NOT city = 'Lisbon', and how many satisfy city IS NOT NULL AND city != 'Lisbon'.",
                "Explain to a colleague why a filter on strftime('%Y', order_date) may be slower than one on order_date, in terms of what the database must read.",
            ],
            "build_step": 3,
        },
        # ── 3 ─────────────────────────────────────────────────────────────────────
        {
            "title": "ORDER BY and LIMIT",
            "definition": "ORDER BY sorts the result by one or more expressions, and LIMIT returns only the first rows of that sorted result.",
            "application": "ORDER BY date DESC LIMIT 10 retrieves the ten most recent records without transferring the full history.",
            "pitfall": "Applying LIMIT without ORDER BY returns an arbitrary set that can change between runs, so 'top ten' has no defined meaning.",
            "objectives": [
                "Sort by several keys with independent directions, and predict where NULLs appear in SQLite and how to move them.",
                "Write a top-N or paging query whose result is fully determined, by ending the ORDER BY with a unique tie-breaker.",
                "Implement a multi-key sort with repeated stable sorts, as order_by does in Step 4 of the build.",
            ],
            "sections": [
                {
                    "title": "Sorting by several keys",
                    "body": (
                        "ORDER BY takes a list of sort keys, each with its own direction: ASC for ascending, the default, or DESC for descending. Rows are compared on the first key; only rows that tie on it are compared on the second, and so on. This is lexicographic order, the order of a dictionary, where the second letter matters only between words with the same first letter. A key can be a column, an expression such as amount * quantity, an alias from the SELECT list, or a column that is not selected at all."
                        "\n\n"
                        "There is an elegant way to produce this order with a stable sort, one that never reorders rows that compare equal. Sort by the last key first, then sort the result by the key before it, and so on, finishing with the first key. Each pass orders the rows that differ on its key and keeps, for rows that tie, the order left by the earlier passes. After the final pass the rows are ordered by the first key, ties by the second, and so on."
                        "\n\n"
                        "Python's sort is stable, and its reverse option keeps it stable, so this is how order_by in Step 4 of the build handles one key descending and another ascending, and the code below checks it against SQLite."
                    ),
                },
                {
                    "title": "Where NULLs go",
                    "body": (
                        "NULL is not a value, so it has no natural place in an order, and databases disagree about where to put it. SQLite treats NULL as smaller than every other value: NULLs come first in ascending order and last in descending order. PostgreSQL does the opposite by default and treats NULL as larger than every value, so the same query can return a different first row on the two databases."
                        "\n\n"
                        "Both accept an explicit instruction, NULLS FIRST or NULLS LAST after a sort key, and the code below shows SQLite honouring ORDER BY amount NULLS LAST. Use it whenever the first rows of a result are what matters, as in a top-N query, because the default may put a missing value in first place."
                        "\n\n"
                        "In Python, a NULL-aware sort needs a key that never compares None with a number, because None < 5 raises a TypeError. The pair (value is not None, value) does it. Its first element is False for a NULL and True otherwise, so NULLs sort first; two non-NULL values have equal first elements and are compared by the value itself. Descending order with NULLs last then comes for free from reverse=True."
                    ),
                },
                {
                    "title": "Ties, LIMIT and determinism",
                    "body": (
                        "LIMIT n returns the first n rows of the sorted result, and OFFSET k skips k rows first. The extreme case is a LIMIT without any ORDER BY: 'the first ten rows' are then whatever rows the database happens to produce first. A subtler form of the same problem hides in queries that do sort. If rows tie on every sort key, their relative order is not defined, and when a tie straddles the cut-off, the result itself is not defined."
                        "\n\n"
                        "In the shop, the fourth-largest amount is 80, shared by orders 103 and 109, so ORDER BY amount DESC LIMIT 4 may legitimately return either of them. A query is deterministic only when its sort keys identify each row, and that is easy to guarantee: end the ORDER BY with a key column. ORDER BY amount DESC, order_id LIMIT 4 has exactly one correct answer."
                        "\n\n"
                        "Paging with LIMIT and OFFSET needs the same tie-breaker and has two further costs. To return page 200, the database must still produce and discard the rows of the first 199 pages. And if rows are inserted between two requests, rows shift across page boundaries and are shown twice or never. Keyset paging asks instead for the rows after the last one shown; for the order amount DESC, order_id, after a row with amount 80 and order_id 103 that is WHERE amount < 80 OR (amount = 80 AND order_id > 103)."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a top four and a second page",
                "body": (
                    "List the twelve orders by amount, largest first: 210 (order 105), 150 (111), 120 (101), 80 (103), 80 (109), 60 (107), 60 (112), 45 (106), 35 (102), 25 (110), 15 (108) and, last, the missing amount of order 104, which SQLite places at the end of a descending sort."
                    "\n\n"
                    "The top four by amount is 105, 111, 101 and then one of 103 and 109, which tie at 80. With order_id as a tie-breaker the fourth place goes to 103, because 103 comes before 109 in ascending order. Without it, SQLite 3.54 happened to return 103 when we ran the query, but nothing guarantees that; another database, or the same one after the table has been rebuilt, may return 109."
                    "\n\n"
                    "With five orders per page, page 2 is LIMIT 5 OFFSET 5: orders 107, 112, 106, 102 and 110, with amounts 60, 60, 45, 35 and 25. Page 3 holds the last two rows, 108 and 104, so twelve rows make three pages, the last one partly filled. Ascending order turns the list round with one difference: the NULL now comes first, so the three smallest are 104 (no amount), 108 (15) and 110 (25), and ORDER BY amount NULLS LAST would start at 108 instead."
                ),
            },
            "code": {
                "title": "Sorting with NULLs, ties and pages, in SQL and in Python",
                "source": _CODE_ORDER,
                "explanation": "The top four with a tie-breaker is 105, 111, 101 and 103. Ascending, the missing amount of order 104 comes first; with NULLS LAST the list starts at 108 (15), 110 (25) and 102 (35). Descending, the NULL is last: the final two rows are 108 and 104. Page 2 at five per page is 107, 112, 106, 102 and 110. The fourth-place amount, 80, is shared by orders 103 and 109. Finally, two stable Python sorts, by amount descending and then by status, reproduce SQLite's ORDER BY status, amount DESC exactly.",
            },
            "practice": [
                "In Step 4 of the build notebook, use order_by and limit to list the three most recent orders, breaking ties by order_id, and compare with SQLite using same_rows with ordered=True.",
                "Write the keyset condition for the page after the row with amount 60 and order_id 112 in the order amount DESC, order_id. Run it with LIMIT 5, explain why order 104 is missing from the result, and fix the condition.",
                "Show with three rows of your own that sorting by the first key and then by the second key, with a stable sort, gives the wrong two-key order.",
            ],
            "build_step": 4,
        },
        # ── 4 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Aggregates",
            "definition": "Aggregate functions such as COUNT, SUM, AVG, MIN and MAX collapse many rows into one summary value.",
            "application": "COUNT(*) counts rows while COUNT(column) skips NULLs, a difference that matters when measuring completeness.",
            "pitfall": "Averaging group averages from groups of different sizes gives each group equal weight and misstates the overall mean.",
            "objectives": [
                "Compute COUNT(*), COUNT(column), SUM, AVG, MIN and MAX by hand on a column with NULLs, and state what each returns for no rows.",
                "Combine group summaries correctly by adding sums and counts instead of averaging averages.",
                "Implement the five aggregates with SQL's NULL rules, as aggregate does in Step 5 of the build.",
            ],
            "sections": [
                {
                    "title": "Five aggregates and their NULL rules",
                    "body": (
                        "An aggregate takes a column of values and returns one value. All five standard aggregates first discard the NULLs and then work on what is left:"
                        "\n\n"
                        "- COUNT(column) is the number of non-NULL values, while COUNT(*) is the number of rows, NULL or not;"
                        "\n"
                        "- SUM adds the non-NULL values;"
                        "\n"
                        "- AVG is their sum divided by their count;"
                        "\n"
                        "- MIN and MAX return the smallest and the largest non-NULL value, and work on text and dates as well as on numbers."
                        "\n\n"
                        "When no non-NULL value is left, COUNT returns 0, but SUM, AVG, MIN and MAX return NULL. A sum of nothing being NULL rather than 0 surprises people, and it spreads, because NULL plus anything is NULL. COALESCE(SUM(amount), 0) restores a zero where zero is the meaning you want; SQLite also offers TOTAL(amount), which returns 0.0 for no rows."
                        "\n\n"
                        "On the shop orders COUNT(*) is 12 and COUNT(amount) is 11, because order 104 has no amount. The gap between the two counts is itself a measure of completeness, and it is worth reporting beside every average."
                    ),
                },
                {
                    "title": "The mathematics of combining averages",
                    "body": (
                        "Split the rows into groups g = 1, …, G, where group g has n_g non-NULL values with sum S_g and mean m_g = S_g / n_g. The overall mean is the total sum over the total count:"
                        "\n\n"
                        "    m = (S_1 + … + S_G) / (n_1 + … + n_G) = Σ n_g·m_g / Σ n_g"
                        "\n\n"
                        "The overall mean is therefore a weighted mean of the group means, each group weighted by its size n_g. The unweighted mean of the group means, (m_1 + … + m_G) / G, equals it only when every group has the same size, or every group has the same mean. With unequal sizes it gives a small group the same say as a large one."
                        "\n\n"
                        "The practical rule follows directly: to combine summaries, keep sums and counts, which add up across groups, and divide only at the end. Means, medians and percentages do not add up. The same rule applies to ratios such as revenue per customer across regions: add the revenues, add the customers, then divide. It is also why a reporting table should store SUM and COUNT columns rather than precomputed averages, so that any later grouping can still be computed exactly."
                    ),
                },
                {
                    "title": "Integer division, DISTINCT and types",
                    "body": (
                        "Three details catch out new SQL users. First, integer division: in SQLite, as in PostgreSQL, dividing one integer by another discards the fraction, so 7 / 2 is 3 while 7 / 2.0 is 3.5. AVG always returns a floating-point number, but a ratio you compute yourself, such as SUM(status = 'paid') / COUNT(*), needs one side converted, for example by multiplying it by 1.0."
                        "\n\n"
                        "Second, DISTINCT inside an aggregate removes duplicates before aggregating. COUNT(DISTINCT customer_id) counts the customers who ordered, 7 in the shop, where COUNT(customer_id) counts the orders with a known customer, 11. SUM(DISTINCT amount) is rarely what anyone means: two different orders of 80 would be counted once."
                        "\n\n"
                        "Third, MIN and MAX follow the column's comparison rules. On text they are alphabetical by character code, which for ISO dates stored as text is also chronological, so MIN(order_date) gives a customer's first order date. On text that only looks numeric the order is alphabetical too, and the maximum of '9' and '10' is '9'. Checking the types in a column takes one query, SELECT typeof(amount), COUNT(*) FROM orders GROUP BY 1, and is worth running on any data you did not load yourself."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the average order, three ways",
                "body": (
                    "Over the 12 shop orders the amounts sum to 880 across 11 non-NULL values, so AVG(amount) is 880 / 11 = 80.0. Grouped by status, the summaries are: paid, 8 amounts summing to 725, mean 90.625; refunded, 1 amount of 80; pending, 1 amount of 60, because the other pending order has no amount; cancelled, 1 amount of 15."
                    "\n\n"
                    "Averaging the four group means gives (90.625 + 80 + 60 + 15) / 4 = 61.40625. That number describes no order and no customer: it gives the single cancelled order the same weight as the eight paid ones. Combining the sums and the counts instead gives (725 + 80 + 60 + 15) / (8 + 1 + 1 + 1) = 880 / 11 = 80.0, the true overall mean, as the formula Σ n_g·m_g / Σ n_g promises: (8 × 90.625 + 80 + 60 + 15) / 11 = 80.0."
                    "\n\n"
                    "A third wrong answer comes from dividing by the wrong count. SUM(amount) / COUNT(*) is 880 / 12 = 73.3333, the mean you get by treating the missing amount as 0. Whether that is right depends on what the NULL means: an unknown amount should be left out, and a known zero should not have been stored as NULL in the first place."
                ),
            },
            "code": {
                "title": "Group means, weighted means and empty aggregates",
                "source": _CODE_AGGREGATES,
                "explanation": "SQLite confirms the hand calculation: COUNT(*) 12, COUNT(amount) 11, SUM 880, AVG 80.0, MIN 15 and MAX 210. The four status groups have means 15.0, 90.625, 60.0 and 80.0; their unweighted mean is 61.40625, while the sum of the sums over the sum of the counts gives back 80.0. Dividing by COUNT(*) gives 73.3333. With no matching rows, COUNT is 0, SUM is None and TOTAL is 0.0. Finally, 7 / 2 is 3 but 7 / 2.0 is 3.5.",
            },
            "practice": [
                "In Step 5 of the build notebook, apply aggregate with each of the five functions to the amounts of the two pending orders, and explain every result.",
                "A dashboard shows the average order value per country and an 'overall' figure computed as the mean of the country averages. Describe the data that would make the overall figure most misleading, and name the two columns the dashboard should store instead.",
                "Compute the share of shop orders that are paid in SQLite with SUM(status = 'paid') / COUNT(*) and with 1.0 * SUM(status = 'paid') / COUNT(*), and explain why the two results differ.",
            ],
            "build_step": 5,
        },
        # ── 5 ─────────────────────────────────────────────────────────────────────
        {
            "title": "GROUP BY and HAVING",
            "definition": "GROUP BY partitions rows into groups by key and computes aggregates within each, while HAVING filters the resulting groups.",
            "application": "Grouping sales by region and month makes seasonal and regional differences visible in a single result.",
            "pitfall": "Selecting a non-aggregated column that is absent from GROUP BY returns an arbitrary value in databases that permit it.",
            "objectives": [
                "Group rows by one or more keys, compute aggregates per group, and predict the number of output rows.",
                "Decide whether a filter belongs in WHERE (rows) or in HAVING (groups), and show how the choice changes a result.",
                "Implement grouping with a dictionary of key tuples, including NULL keys and the empty-input rule, as group_by does in Step 6 of the build.",
            ],
            "sections": [
                {
                    "title": "Grouping, step by step",
                    "body": (
                        "GROUP BY status asks the database to do three things. It partitions the rows that survived WHERE into groups, one per distinct value of the key. It computes each aggregate once per group, over that group's rows only. And it outputs one row per group: the key values followed by the aggregates. A grouped query therefore has exactly as many output rows as there are distinct key combinations among its input rows, a prediction you can check."
                        "\n\n"
                        "With several keys, as in GROUP BY city, status, a group is a combination of values that actually occurs. Combinations with no rows do not appear, so a month without sales is simply missing from a monthly report rather than shown as 0; Lesson 8 shows how to supply the missing months."
                        "\n\n"
                        "In a program, the natural implementation is a dictionary from the tuple of key values to the list of rows with that key. One pass over the table fills it, and a pass over the dictionary computes the aggregates. Hash-based grouping like this is one of the strategies databases use. The other sorts the rows by the key so that each group's rows are adjacent, which is why grouped results often come out sorted, although nothing guarantees it without an ORDER BY."
                    ),
                },
                {
                    "title": "WHERE before, HAVING after",
                    "body": (
                        "WHERE and HAVING both filter, but at different moments. WHERE runs before grouping and tests individual rows, so it cannot mention an aggregate: when it runs, no group exists yet. HAVING runs after the aggregates have been computed and tests whole groups, so it can, and usually does, mention them: HAVING COUNT(*) >= 2 keeps the groups with at least two rows."
                        "\n\n"
                        "The two are not interchangeable even where both are allowed. Putting status = 'paid' in WHERE removes the other orders before the sums are computed, so each customer's total is a paid total. Leaving it out and filtering the totals in HAVING includes refunded and pending amounts in the sums. On the shop data, the customers with a paid total above 100 are 3, 1 and 7; without the WHERE, customer 2 also qualifies, with 140 made up of a refunded order and a pending one, neither of which is revenue."
                        "\n\n"
                        "A filter on a grouping key, such as city = 'Lisbon', gives the same answer in either place, but WHERE is better, because it removes rows before the work of grouping. As a rule, filter rows in WHERE and use HAVING only for conditions on aggregates. Step 6 of the build makes the difference concrete: HAVING is where applied to the relation that group_by returns."
                    ),
                },
                {
                    "title": "NULL keys, empty input and bare columns",
                    "body": (
                        "Three edge cases decide whether a grouping engine matches SQL. First, NULL keys. Although NULL = NULL is UNKNOWN in a condition, GROUP BY puts all the NULLs of a key into one group. The two shop customers without a city form a single group with key NULL, which a report should label explicitly rather than drop."
                        "\n\n"
                        "Second, empty input. An aggregate query without GROUP BY always returns exactly one row, so SELECT COUNT(*), SUM(amount) FROM orders WHERE amount > 1000 returns 0 and NULL. The same query with GROUP BY status returns no rows at all, because there are no groups. Code that reads the first row of a grouped result must allow for there being none."
                        "\n\n"
                        "Third, bare columns: a selected column that is neither a grouping key nor inside an aggregate. Within a group it can take several values, so the query has no single correct answer. PostgreSQL rejects such a query, except when the grouping key is the primary key of the column's table, which fixes every other column of that table. SQLite accepts it and returns the value from one of the group's rows: in the code below it reports Ana for Lisbon, although Chloe and Gus are equally entitled. The build's group_by cannot produce a bare column at all, which is the safer design."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: paid totals per customer",
                "body": (
                    "Group the shop's paid orders by customer. WHERE status = 'paid' keeps 8 of the 12 orders, and GROUP BY customer_id puts them into 6 groups: customer 1 (120 + 35 = 155), customer 3 (210 + 45 = 255), customer 4 (60), customer 6 (80), customer 7 (150), and a NULL group for the guest order of 25. Six groups means six output rows, which you can check: COUNT(DISTINCT customer_id) over the paid orders is 5, plus one for the NULL key."
                    "\n\n"
                    "HAVING SUM(amount) > 100 then keeps three groups: customer 3 with 255, customer 1 with 155 and customer 7 with 150. Customers 4 and 6 and the guest group fail the test, and customers 2, 5 and 8 never formed a group, because they have no paid orders."
                    "\n\n"
                    "Now drop the WHERE clause and keep the HAVING. Customer 3's sum is unchanged at 255, because the pending order 104 has no amount. But customer 2 now has a group of two orders, 80 refunded and 60 pending, totalling 140, and passes the test. The query runs, the additions are correct, and a customer is reported as a big spender for money the shop never kept."
                ),
            },
            "code": {
                "title": "WHERE, HAVING, NULL groups and a bare column",
                "source": _CODE_GROUPS,
                "explanation": "Customers per city come out as NULL 2, Faro 1, Lisbon 3 and Porto 2: the two missing cities form one group. The paid totals per customer include the guest group (None, 25); HAVING SUM(amount) > 100 keeps 3 (255), 1 (155) and 7 (150), and without the paid filter customer 2 joins them with 140. Customers 1, 2 and 3 have two or more orders. The last line shows SQLite accepting the bare column name and reporting Dev, Eva, Ana and Ben, one name per city chosen by the database.",
            },
            "practice": [
                "In Step 6 of the build notebook, use group_by and where to list the statuses whose orders total at least 100, and check the result against SQLite with a HAVING query.",
                "Before running SELECT city, status, COUNT(*) FROM customers JOIN orders ON customers.customer_id = orders.customer_id GROUP BY city, status on the shop data, predict its number of rows by listing the combinations that occur.",
                "Rewrite SELECT city, name, COUNT(*) FROM customers GROUP BY city so that it has one correct answer, once with MIN(name) and once by adding name to the GROUP BY, and state the grain of each result.",
            ],
            "build_step": 6,
        },
        # ── 6 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Joins",
            "definition": "A join combines rows from two tables on a matching condition, with INNER, LEFT, RIGHT and FULL variants controlling the treatment of unmatched rows.",
            "application": "A LEFT JOIN from customers to orders keeps customers with no orders, which an INNER JOIN would silently drop.",
            "pitfall": "Joining on a non-unique key duplicates rows and inflates SUM results without any error.",
            "objectives": [
                "Choose between INNER and LEFT JOIN by deciding which unmatched rows the question needs to keep.",
                "Predict the row count of a join from the keys on each side, and detect fan-out before it inflates a sum.",
                "Implement nested-loop and hash joins and explain their costs of |L|·|R| and about |L| + |R| steps, as in Step 7 of the build.",
            ],
            "sections": [
                {
                    "title": "Matching rows: inner, left, right and full",
                    "body": (
                        "A join pairs each row of one table with the rows of another that satisfy the ON condition, usually the equality of a foreign key and a key, such as ON orders.customer_id = customers.customer_id. An output row contains the columns of both rows. The join types differ only in what happens to rows without a partner:"
                        "\n\n"
                        "- INNER JOIN keeps only the matched pairs;"
                        "\n"
                        "- LEFT JOIN also keeps every unmatched row of the left table, with NULL in all of the right table's columns;"
                        "\n"
                        "- RIGHT JOIN does the same for the right table, and is a LEFT JOIN with the tables swapped;"
                        "\n"
                        "- FULL JOIN keeps the unmatched rows of both sides."
                        "\n\n"
                        "The choice is a statement about the population the question is about. Revenue for every customer needs a LEFT JOIN from customers, so that a customer with no orders appears with no revenue; an INNER JOIN silently restricts the answer to customers who ordered. A NULL key never matches, not even another NULL, so a guest order without a customer_id disappears from every inner join on that key. SQLite has supported RIGHT and FULL joins only since version 3.39, so code that must run on older versions should stick to LEFT."
                    ),
                },
                {
                    "title": "How databases find the matches",
                    "body": (
                        "The simplest algorithm is the nested-loop join: for each left row, scan all the right rows and keep the pairs whose keys are equal. It works for any ON condition, including inequalities such as a.start <= b.day, but it makes |L| × |R| comparisons, a million for a thousand rows on each side."
                        "\n\n"
                        "The hash join makes one pass over the right table to build a hash table, in Python a dictionary, from each key value to the rows with that value, and then one pass over the left table to look each key up. Its cost grows with |L| + |R| plus the number of output rows, so on the build's 4,000 orders and 1,000 customers it needs 5,000 steps where the nested loop needs 4,000,000. It only works for equality, because a dictionary can find equal keys but not smaller ones."
                        "\n\n"
                        "A third strategy, the merge join, sorts both inputs by the key and walks through them together; it is attractive when the inputs are already sorted, for example by an index. Databases choose among these methods with a query optimiser, so you rarely pick one yourself, but their costs explain why a join on an inequality, or on a computed expression, can be dramatically slower than a join on a plain key."
                    ),
                },
                {
                    "title": "Cardinality and fan-out",
                    "body": (
                        "Before writing a join, predict how many rows it will return. If the right key is unique, as customers.customer_id is, each left row matches at most one right row, and an inner join from orders to customers has at most as many rows as orders: in the shop, 11 of the 12, because the guest order has no partner. If the key is not unique on either side, every pair of matching rows produces an output row, and the counts multiply."
                        "\n\n"
                        "This multiplication is called fan-out, and it is dangerous because it raises no error. In the code below one order was paid in two instalments, so joining orders to payments repeats that order, and SUM(o.amount) rises from 470 to 680 although no order changed. The fix is to bring every table to the grain of the result before joining, here by summing the payments per order in a subquery."
                        "\n\n"
                        "Two checks catch fan-out cheaply: compare COUNT(*) before and after the join with your prediction, and test the join key for uniqueness on the side you believe is unique, with the key test from Lesson 1."
                    ),
                },
                {
                    "title": "Filters on outer joins: ON or WHERE",
                    "body": (
                        "With an inner join it makes no difference whether a condition on the right table sits in ON or in WHERE. With a LEFT JOIN it makes all the difference. A condition in ON is part of the matching: a left row whose right rows all fail it still appears once, padded with NULLs. A condition in WHERE is applied after the join, to the padded rows too, and a padded row has NULL in every right column, so a test such as o.amount > 100 is UNKNOWN and the row is dropped."
                        "\n\n"
                        "On a four-customer extract of the shop, LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.amount > 100 returns 4 rows: Ana and Chloe with their large orders, Ben and Hana padded with NULLs. Moving o.amount > 100 into WHERE returns 2 rows, and the LEFT JOIN has quietly become an inner join."
                        "\n\n"
                        "The rule of thumb: conditions that say which right rows count as a match belong in ON, and conditions that say which result rows you want belong in WHERE. The one test on the right table that is safe in WHERE after a LEFT JOIN is IS NULL on a right key, which deliberately keeps only the unmatched rows: the anti-join that finds customers with no orders."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: three joins, three populations",
                "body": (
                    "The shop's 8 customers and 12 orders can be joined in three ways that return three different populations. The inner join on customer_id returns 11 rows: every order whose customer exists. The left join from customers returns 12 rows: the same 11 plus Hana, who has no orders, with NULLs in every order column. The left join from orders also returns 12 rows, but its twelfth row is different: the guest order 110, with NULLs in every customer column."
                    "\n\n"
                    "Now total the order amounts by city through the inner join: Lisbon 560 (Ana 155, Chloe 255 and Gus 150, as Chloe's pending order has no amount), Porto 220, Faro 15, and 60 for the NULL city, 855 in all. The orders table on its own sums to 880. The missing 25 is the guest order, which has no customer and therefore no city, and fell out of the inner join without any message."
                    "\n\n"
                    "Neither number is wrong; they answer different questions. 855 is the order value attributable to known customers, and 880 is all order value. A report that shows the first while calling it the second is wrong, and the way to notice is to reconcile the joined total with the single-table total, as this example just did."
                ),
            },
            "code": {
                "title": "Inner and left joins, ON versus WHERE, and fan-out",
                "source": _CODE_JOINS,
                "explanation": "On the four-customer extract the inner join has 4 rows and the left join 5; the extra row is Hana, whom the anti-join with IS NULL finds. The amount filter in ON keeps all 4 customers, while in WHERE it leaves 2. Joining orders to payments turns 5 rows into 6, because order 105 was paid in two instalments, and the order total rises from 470 to 680. Summing the payments per order before the join restores 470.",
            },
            "practice": [
                "In Step 7 of the build notebook, call hash_join with orders on the left and customers on the right as a left join, and find the row that has NULLs in every customer column.",
                "Predict the number of rows of SELECT * FROM orders o1 JOIN orders o2 ON o1.customer_id = o2.customer_id on the shop data from the orders per customer, then check it in SQLite.",
                "Rewrite the payments query so that it reports, per order, the amount and the total paid without fan-out, and list the orders whose payments do not add up to the amount.",
                "Time nested_loop_join and hash_join from Step 7 on tables of 500, 1,000 and 2,000 rows each, and describe how each time grows as the tables double.",
            ],
            "build_step": 7,
        },
        # ── 7 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Subqueries",
            "definition": "A subquery is a query nested inside another, usable as a scalar value, an IN list or a derived table in FROM.",
            "application": "A subquery can compute a per-customer total first, then filter customers above the overall average.",
            "pitfall": "A scalar subquery that returns more than one row raises an error at run time, so its cardinality must be guaranteed.",
            "objectives": [
                "Use a subquery as a scalar value, as an IN list and as a derived table in FROM, and say which shape of result each position requires.",
                "Explain why NOT IN returns no rows when its subquery yields a NULL, and write the NOT EXISTS version that does not.",
                "Guarantee the cardinality of a scalar subquery, and implement the check, as scalar_subquery does in Exercise 3 of the build.",
            ],
            "sections": [
                {
                    "title": "Three shapes of subquery",
                    "body": (
                        "A subquery is a complete SELECT in parentheses inside another statement, and where it may appear depends on the shape of its result:"
                        "\n\n"
                        "- a scalar subquery returns one row with one column and can stand wherever a single value can, as in WHERE amount > (SELECT AVG(amount) FROM orders);"
                        "\n"
                        "- a list subquery returns one column and feeds IN or NOT IN, as in WHERE customer_id IN (SELECT customer_id FROM orders WHERE status = 'paid');"
                        "\n"
                        "- a derived table returns any number of rows and columns and stands in FROM like a table, as in FROM (SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY customer_id)."
                        "\n\n"
                        "The derived table is the most general. It lets you aggregate first and then filter, join or aggregate again, which a single level of GROUP BY cannot do. The build's executor shows why this works: a subquery's result is just another relation, and run_with in Exercise 2 registers such results under a name, which is what a derived table, and a CTE, does. Most analytical questions with the word 'than' in them, such as customers who spent more than the average customer, need a subquery or a CTE."
                    ),
                },
                {
                    "title": "Correlated subqueries and EXISTS",
                    "body": (
                        "A correlated subquery refers to a column of the outer query, so its result can differ for each outer row:"
                        "\n\n"
                        "    SELECT name FROM customers c"
                        "\n"
                        "    WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)"
                        "\n\n"
                        "Conceptually the subquery runs once per customer. EXISTS is TRUE if the subquery returns at least one row and FALSE otherwise; it is never UNKNOWN, and it ignores what the subquery selects, which is why SELECT 1 is customary. NOT EXISTS keeps the customers without a matching order."
                        "\n\n"
                        "'Conceptually runs once per row' describes the meaning, not the execution. Optimisers commonly turn EXISTS and IN into semi-joins and NOT EXISTS into anti-joins, which use the same hash or merge strategies as ordinary joins. A semi-join differs from an inner join in one important way: each outer row appears at most once, however many matches it has, so EXISTS cannot cause fan-out. That makes it the right tool for 'customers with at least one paid order', where an inner join would repeat a customer once per paid order."
                    ),
                },
                {
                    "title": "NOT IN and NULL",
                    "body": (
                        "NOT IN hides the most notorious NULL trap in SQL. The condition x NOT IN (a, b, c) means x != a AND x != b AND x != c. If the list contains a NULL, one of those comparisons is UNKNOWN, so the whole AND can be FALSE or UNKNOWN but never TRUE, and WHERE keeps no rows at all."
                        "\n\n"
                        "In the shop, the guest order has a NULL customer_id. The question 'which customers have no orders?' written as customer_id NOT IN (SELECT customer_id FROM orders) therefore returns nothing, although Hana has never ordered. The same question written with NOT EXISTS returns Hana, because NOT EXISTS only asks whether a matching row exists, and the comparison o.customer_id = c.customer_id is simply not TRUE for the guest order."
                        "\n\n"
                        "The safe habits are to prefer NOT EXISTS for anti-joins, to filter the NULLs out inside the subquery with WHERE customer_id IS NOT NULL, or to use a LEFT JOIN with an IS NULL test as in Lesson 6. The positive form, IN, does not suffer in the same way: x IN (a, NULL) is TRUE when x = a and UNKNOWN otherwise, and WHERE drops an UNKNOWN row just as it drops a FALSE one."
                    ),
                },
                {
                    "title": "Cardinality: one row, an error, or neither",
                    "body": (
                        "A scalar subquery promises one value. With no rows it yields NULL, which is usually what you want: the comparison becomes UNKNOWN and the row is dropped. With more than one row, databases differ. PostgreSQL raises an error at run time. SQLite does not: it silently uses the first row the subquery produces, as the code below shows by returning order 104 from a subquery that matches two pending orders. A mistake that stops the query in one database produces a plausible wrong answer in the other."
                        "\n\n"
                        "Guarantee the cardinality by construction rather than by hope. An aggregate without GROUP BY, such as SELECT AVG(amount) FROM orders, always returns exactly one row. A lookup by a key, WHERE customer_id = 3, returns at most one row if, and only if, the column really is a key, which the key test from Lesson 1 can confirm. A subquery that needs ORDER BY and LIMIT 1 to return one row is a sign that the question is ambiguous: decide which row you mean, and say so in the ORDER BY."
                        "\n\n"
                        "Exercise 3 of the build makes the check explicit with a function that refuses a result with more than one row or more than one column."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: customers who spent more than the average customer",
                "body": (
                    "The question has two levels: a total per customer, then a comparison with the average of those totals. Restricting to paid orders with a known customer leaves 7 orders, and grouping them by customer gives 5 totals: customer 1, 155; customer 3, 255; customer 4, 60; customer 6, 80; customer 7, 150. They sum to 700, so the average total per paying customer is 700 / 5 = 140."
                    "\n\n"
                    "Three customers exceed 140: 3 (255), 1 (155) and 7 (150). In SQL the totals come from a derived table or a CTE, and the 140 from a scalar subquery over the same totals, SELECT AVG(total) FROM totals, which is guaranteed to return one row because it aggregates without GROUP BY."
                    "\n\n"
                    "Compare this with the average order, AVG(amount) over the 11 orders with an amount, which is 80, and the orders above it: 101, 105 and 111, with 120, 210 and 150. 'Above the average order' and 'above the average customer' are different questions with different answers, and the level of aggregation inside the subquery decides which one a query answers. Writing the grain of each subquery beside it, as a comment, keeps the two apart."
                ),
            },
            "code": {
                "title": "Scalar, list and derived-table subqueries, and the NOT IN trap",
                "source": _CODE_SUBQUERIES,
                "explanation": "The orders above the average amount of 80 are 101, 105 and 111. IN finds the five customers with a paid order. NOT IN returns an empty list, because the subquery includes the guest order's NULL, while NOT EXISTS correctly returns Hana. The derived table aggregates the paid totals and then filters them, giving 3 (255), 1 (155) and 7 (150). The last line shows SQLite answering a scalar subquery that matches two pending orders with the first one, 104, instead of raising an error.",
            },
            "practice": [
                "In Exercise 3 of the build notebook, combine scalar_subquery and run_with to list the paid orders whose amount is above the average paid amount, and compare the result with SQLite.",
                "Rewrite customer_id NOT IN (SELECT customer_id FROM orders) in two other ways that return Hana, and explain why each one is immune to the NULL.",
                "Write an inner join that lists the customers with at least one paid order, show that it repeats Ana, and remove the repetition with EXISTS.",
            ],
            "build_step": 9,
        },
        # ── 8 ─────────────────────────────────────────────────────────────────────
        {
            "title": "Common table expressions",
            "definition": "A common table expression names a subquery with WITH so that later parts of the same statement can reference it, and it can be recursive.",
            "application": "Breaking a long analysis into named CTEs makes each step readable and independently checkable.",
            "pitfall": "Referring to a CTE from a later, separate statement fails because its scope is the single statement that defines it.",
            "objectives": [
                "Break an analysis into named steps with WITH, and check the row count of each step on its own.",
                "State the scope of a CTE and explain why a later, separate statement cannot use it, as run_with shows in Exercise 2 of the build.",
                "Write a recursive CTE with an anchor, a recursive step and a stopping condition, and use it to fill the gaps in a time series.",
            ],
            "sections": [
                {
                    "title": "Naming the steps of a query",
                    "body": (
                        "A common table expression puts a name on a subquery at the start of a statement:"
                        "\n\n"
                        "    WITH paid AS (SELECT customer_id, amount FROM orders WHERE status = 'paid'),"
                        "\n"
                        "         totals AS (SELECT customer_id, SUM(amount) AS total FROM paid GROUP BY customer_id)"
                        "\n"
                        "    SELECT * FROM totals WHERE total > 100"
                        "\n\n"
                        "Each CTE can use the ones defined before it, so a long analysis reads from top to bottom as a pipeline of named steps, instead of from the inside out as nested derived tables do. That readability is the main reason to use them. A name also lets a statement refer to the same intermediate result twice, for example once to compute the average total and once to compare each total with it, without repeating the subquery."
                        "\n\n"
                        "The pipeline shape gives a natural way to check the work. Each CTE is a query on its own: replace the final SELECT with SELECT COUNT(*) FROM paid, then with SELECT COUNT(*) FROM totals, and compare each count with what the grain says it should be."
                        "\n\n"
                        "A step whose row count surprises you is where the mistake is, and you find it before the final number has been reported."
                    ),
                },
                {
                    "title": "Scope and evaluation",
                    "body": (
                        "A CTE exists only inside the statement that defines it. Once the statement has run, the name is gone, and a second statement that refers to it fails; in SQLite the error is 'no such table'. To reuse an intermediate result across statements you need a view, which stores the query under a name in the database, or a temporary table, which stores the rows for the rest of the session."
                        "\n\n"
                        "The build's run_with in Exercise 2 implements this scope in four lines: it copies the dictionary of tables, adds each CTE's result to the copy, and runs the final query on the copy, so the original dictionary never sees the names."
                        "\n\n"
                        "Whether a database computes a CTE once and keeps its rows, or substitutes its definition into the main query like a derived table, is the optimiser's decision, and it varies between databases and versions; some let you state a preference with MATERIALIZED or NOT MATERIALIZED. For correctness this rarely matters, because a CTE gives the same rows either way. For speed it can: a CTE used several times may be cheaper to compute once, while a substituted CTE lets the optimiser push a filter from the main query down into it."
                    ),
                },
                {
                    "title": "Recursive CTEs",
                    "body": (
                        "WITH RECURSIVE lets a CTE refer to itself, which makes it possible to generate rows rather than only select them. A recursive CTE has two parts joined by UNION ALL: an anchor query that produces the first rows, and a recursive query that produces new rows from the rows of the previous round. Evaluation repeats the recursive part on the newest rows until it produces none, so the recursive part must contain a condition that eventually stops it. This one produces the six month starts from January to June 2024:"
                        "\n\n"
                        "    WITH RECURSIVE months(m) AS (SELECT '2024-01-01'"
                        "\n"
                        "        UNION ALL SELECT date(m, '+1 month') FROM months WHERE m < '2024-06-01')"
                        "\n\n"
                        "Recursion has two classic uses in analysis. One is generating a calendar or a sequence of numbers, which is how a report shows a month without sales as a row with 0 instead of leaving it out. The other is walking a hierarchy stored as a parent column, such as an organisation chart or a category tree, one level per round. Forgetting the stopping condition gives an infinite loop, so while developing, add a LIMIT to the final query or a depth counter to the CTE. The Advanced SQL course treats recursion in depth."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a pipeline checked step by step",
                "body": (
                    "Write the 'above the average customer' analysis from Lesson 7 as CTEs and check the row count of each step. The first step, paid, keeps the paid orders with a known customer: 7 rows, which you can predict from the shop's 8 paid orders minus the one guest order. The second, totals, groups them by customer: 5 rows, one per distinct customer among those 7 orders, with totals 155, 255, 60, 80 and 150. The third computes AVG(total) over totals: exactly one row, with the value 700 / 5 = 140. The final SELECT keeps the totals above 140: 3 rows, for customers 3, 1 and 7."
                    "\n\n"
                    "Every count can be predicted before it is seen, and each prediction tests one assumption: 7 tests the filter, 5 tests the grouping key, and 1 tests that the average is a scalar. Had the second step returned 6 rows, the guest order would have slipped through as a NULL group, lowering the average to 725 / 6 = 120.83; here the same three customers would still pass, which is exactly why a correct-looking final answer is not enough evidence on its own."
                ),
            },
            "code": {
                "title": "A recursive calendar fills the months without sales",
                "source": _CODE_CTE,
                "explanation": "The recursive CTE generates 6 month starts, from 2024-01-01 to 2024-06-01, and the left join from this calendar keeps every month: January and February appear with 0 orders and 0 revenue, followed by paid revenue of 120 in March, 95 in April, 290 in May and 220 in June. The plain GROUP BY over orders returns only the 4 months that have paid orders, which is how gaps disappear from charts. COALESCE turns the NULL sum of an empty month into 0, and COUNT(p.amount) counts 0 there.",
            },
            "practice": [
                "In Exercise 2 of the build notebook, call run_with with the CTE named paid, then try to run a query on paid with execute and TABLES alone, and explain the KeyError in terms of scope.",
                "Rewrite the derived-table query from Lesson 7 as two CTEs, and add a SELECT COUNT(*) check after each step with its predicted value.",
                "Extend the recursive calendar to the days of June 2024 and report the number of days on which the shop received no order.",
            ],
            "build_step": 9,
        },
        # ── 9 ─────────────────────────────────────────────────────────────────────
        {
            "title": "CASE expressions",
            "definition": "CASE evaluates conditions in order and returns the value of the first matching branch, with ELSE supplying the default.",
            "application": "CASE turns numeric bands into labelled categories such as 'low', 'medium' and 'high' for grouped reporting.",
            "pitfall": "Ordering CASE branches from broad to narrow makes later, more specific branches unreachable.",
            "objectives": [
                "Write a searched CASE whose branches run from the most specific to the most general, and predict the label of every row.",
                "Explain why a NULL falls through to ELSE and why a simple CASE with WHEN NULL never matches, and give missing values their own branch.",
                "Use CASE inside SUM and COUNT for conditional aggregation, and implement first-TRUE-wins with case_when in Step 2 of the build.",
            ],
            "sections": [
                {
                    "title": "How CASE is evaluated",
                    "body": (
                        "A searched CASE expression lists conditions and results:"
                        "\n\n"
                        "    CASE WHEN amount < 50 THEN 'small' WHEN amount < 100 THEN 'medium' ELSE 'large' END"
                        "\n\n"
                        "For each row the database tests the conditions in order and returns the result of the first one that is TRUE; later branches are not considered. If no condition is TRUE, the ELSE result is returned, and if there is no ELSE, the result is NULL. CASE is an expression, not a statement: it produces one value per row and can appear wherever a value can, in SELECT, WHERE, ORDER BY, GROUP BY and inside aggregates."
                        "\n\n"
                        "The simple form, CASE status WHEN 'paid' THEN 1 WHEN 'refunded' THEN -1 ELSE 0 END, compares one expression with each WHEN value using =. It is shorter, but because it uses =, CASE amount WHEN NULL THEN ... never matches: amount = NULL is never TRUE. The code below shows a missing amount labelled 'other' by exactly that construction. Missing values must be caught with the searched form and IS NULL."
                        "\n\n"
                        "The ordered, first-match rule is what case_when in Step 2 of the build implements: a loop over (condition, value) pairs that returns at the first condition that is TRUE, and returns the default otherwise."
                    ),
                },
                {
                    "title": "Ordering branches and catching NULL",
                    "body": (
                        "Because the first TRUE branch wins, order the branches from narrow to broad. Every amount below 50 is also below 100, so if amount < 100 comes first, the small branch can never be reached: on the shop orders that version labels 8 orders medium and none small. A good check is to ask, for each branch, whether any value can reach it; a branch whose condition implies an earlier branch's condition is dead."
                        "\n\n"
                        "The other check is what reaches ELSE. A row whose tested column is NULL makes every comparison UNKNOWN, so it reaches ELSE and receives the default label. In the shop, the order without an amount is labelled large, the label for the biggest orders, which is exactly wrong. Adding WHEN amount IS NULL THEN 'unknown' as the first branch moves it into its own category, and the bands become 1 unknown, 4 small, 4 medium and 3 large."
                        "\n\n"
                        "Boundaries need the same care. With strict < tests, an amount of exactly 50 is medium and one of exactly 100 is large. Write the bands down as a small table in a comment, and test one value on each side of every boundary."
                    ),
                },
                {
                    "title": "Conditional aggregation",
                    "body": (
                        "Combined with aggregates, CASE turns rows into columns. SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END) adds only the paid amounts, and COUNT(CASE WHEN status = 'pending' THEN 1 END) counts only the pending orders, because a CASE without ELSE gives NULL for the other rows and COUNT skips NULLs. One GROUP BY customer_id query with several such columns produces a compact pivot table: one row per customer and one column per status."
                        "\n\n"
                        "The ELSE 0 in the SUM and the missing ELSE in the COUNT are deliberate, and swapping them is a classic mistake. COUNT(CASE WHEN ... THEN 1 ELSE 0 END) counts every row, because 0 is not NULL. SUM(CASE WHEN ... THEN amount END) without ELSE adds up correctly, but returns NULL instead of 0 for a customer with no matching rows, which then breaks arithmetic further on."
                        "\n\n"
                        "Conditional aggregation is usually clearer and faster than the alternatives, such as joining the table to itself once per status, or running one query per status and combining the results in a spreadsheet, because the table is read once and every column is computed from the same rows."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: labelling the shop's orders",
                "body": (
                    "Apply CASE WHEN amount < 50 THEN 'small' WHEN amount < 100 THEN 'medium' ELSE 'large' END to the 12 orders. The small band takes the amounts 35, 45, 15 and 25; the medium band 80, 60, 80 and 60; the large band 120, 210 and 150, and also order 104, whose amount is NULL: both conditions are UNKNOWN for it, so it reaches ELSE. The result is 4 small, 4 medium and 4 large, and one of the 'large' orders has no amount at all."
                    "\n\n"
                    "Swap the first two branches and count again. Every amount below 50 now matches amount < 100 first, so the small band is empty: 8 medium and 4 large. Nothing in the query is invalid, and only a count per label reveals that a category has disappeared."
                    "\n\n"
                    "Finally, put WHEN amount IS NULL THEN 'unknown' first. The counts become 1 unknown, 4 small, 4 medium and 3 large, which add up to 12 and describe every order truthfully. A count per label, compared with the total number of rows and with the number of NULLs in the tested column, is a two-line check worth running on every CASE you write."
                ),
            },
            "code": {
                "title": "Branch order, NULLs and a pivot by conditional aggregation",
                "source": _CODE_CASE,
                "explanation": "Narrow-first bands give 4 large, 4 medium and 4 small; broad-first gives 8 medium and no small band; with a NULL branch first the counts are 3 large, 4 medium, 4 small and 1 unknown. The pivot has one row per known customer: customer 1 has 155 paid over 2 orders, customer 2 has 0 paid and 1 pending order, and customer 3 has 255 paid and 1 pending order among 3. The simple CASE with WHEN NULL labels order 104 'other'.",
            },
            "practice": [
                "In Step 2 of the build notebook, extend BANDS with a first branch that labels a missing amount 'unknown', run case_when on every order, and check the four counts against SQLite.",
                "Add two columns to the pivot query: each customer's refunded amount, and the share of their orders that are paid, taking care with integer division.",
                "Write a CASE that assigns each order date to a quarter, Q1 to Q4, and list every boundary date you would test.",
            ],
            "build_step": 2,
        },
        # ── 10 ────────────────────────────────────────────────────────────────────
        {
            "title": "Dates and times",
            "definition": "SQL date functions extract parts of a timestamp, truncate it to a period and add intervals, with names and behaviour varying by database.",
            "application": "Truncating event timestamps to the month is the standard way to build a monthly time series.",
            "pitfall": "Storing dates as text makes comparisons sort '2024-10-01' before '2024-9-01' and blocks date arithmetic.",
            "objectives": [
                "Store dates as zero-padded ISO 8601 text and explain why that format sorts and compares correctly in SQLite.",
                "Truncate timestamps to months with strftime or date(..., 'start of month') and build a monthly series, as month_of does in Exercise 1 of the build.",
                "Write half-open date ranges, compute day differences with julianday, and name the parts of date handling that differ between databases.",
            ],
            "sections": [
                {
                    "title": "How SQLite stores dates",
                    "body": (
                        "SQLite has no separate date or time type. Its date and time functions accept three representations: text in the ISO 8601 form 'YYYY-MM-DD HH:MM:SS', a real number of days since a fixed starting point (the Julian day number, which julianday returns), or an integer number of seconds since 1970-01-01 (Unix time). Text is the most common, because it is readable and, when it is zero-padded and runs from the year down to the second, it sorts alphabetically in exactly the same order as chronologically."
                        "\n\n"
                        "That property breaks as soon as a part is not padded. '2024-9-01' sorts after '2024-10-01', because the comparison is character by character and '9' is greater than '1'. Worse, SQLite's date functions do not recognise '2024-9-01' as a date at all: strftime('%Y-%m', '2024-9-01') returns NULL, so a monthly report silently loses such rows. The real danger is therefore unpadded or non-ISO text, such as '2024-9-01' or '15/03/2024'; well-formed ISO text is exactly what SQLite's date functions expect."
                        "\n\n"
                        "Other databases, such as PostgreSQL, have dedicated DATE and TIMESTAMP types that reject an invalid value when it is inserted. Whatever the database, check incoming dates once, when the data is loaded, rather than in every query."
                    ),
                },
                {
                    "title": "Truncating, extracting and building a series",
                    "body": (
                        "Most analysis needs dates at a coarser grain than they are stored at: day, week, month or year. Truncation maps every timestamp in a period to one label for the period. In SQLite, strftime('%Y-%m', order_date) gives the label '2024-03' for every date in March 2024, and date(order_date, 'start of month') gives the first day of the month, '2024-03-01', which is itself a valid date. PostgreSQL's equivalent is date_trunc('month', order_date). Grouping by the truncated value produces one row per period:"
                        "\n\n"
                        "    SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) FROM orders GROUP BY month"
                        "\n\n"
                        "Extraction pulls out one part instead: strftime('%w', d) gives the day of the week, '0' for Sunday, and strftime('%H', d) the hour, which supports questions such as 'which weekday sells most?'."
                        "\n\n"
                        "A grouped series contains only the periods that have rows, so a month without orders is missing rather than zero, and a line chart drawn from it joins the neighbouring points as if nothing had happened. The calendar from Lesson 8, generated with a recursive CTE and left-joined to the grouped data, restores the empty periods. Exercise 1 of the build implements month truncation in Python as month_of and checks it against strftime."
                    ),
                },
                {
                    "title": "Ranges, differences and time zones",
                    "body": (
                        "Filtering by date range is where most date bugs live. Write ranges as half-open intervals, start included and end excluded: order_date >= '2024-04-01' AND order_date < '2024-05-01'. The alternative, BETWEEN '2024-04-01' AND '2024-04-30', looks equivalent but fails as soon as values carry a time: '2024-04-30 18:00' is greater than '2024-04-30' as text, so the last afternoon of the month is excluded. Half-open ranges also chain without gaps or overlaps, since each month's end is the next month's start."
                        "\n\n"
                        "Differences need a numeric form. julianday(b) - julianday(a) is the number of days between two dates, with a fraction for timestamps; for the shop's first customer, julianday('2024-03-02') - julianday('2024-01-15') is 47.0. Month arithmetic is less tidy, because months differ in length. Adding one month to 31 January has no single right answer, and the SQLite 3.54 we ran returns 2 March; avoid relying on it, and work from the first day of a month where you can."
                        "\n\n"
                        "Finally, time zones. SQLite's 'now' is in UTC. Store timestamps in UTC, convert them only for display, and remember that a 'day' in a report is a day in some time zone, which the report should state."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: monthly order value from text dates",
                "body": (
                    "The shop's orders run from 2 March to 20 June 2024. Truncating order_date with strftime('%Y-%m') puts them into four months: March has 3 orders, 2 of them with an amount, totalling 200; April 3 orders totalling 110; May 2 orders totalling 290; and June 4 orders totalling 280. The four totals add up to 880, the same as SUM(amount) over the whole table, which is the reconciliation check for any grouped series."
                    "\n\n"
                    "Restricting to paid orders gives 120, 95, 290 and 220, as the code in Lesson 8 shows. If a chart is meant to cover the whole first half of 2024, January and February must appear with 0, which only a calendar can supply."
                    "\n\n"
                    "Now suppose one order had been typed as '2024-9-01'. As text it would sort after '2024-10-01', so ORDER BY order_date would place a September order after October ones, and strftime would return NULL for it, so a monthly grouping would put it in a NULL month. Both symptoms have the same cause and the same cure: validate the format when the data arrives, as month_of does by rejecting anything that is not YYYY-MM-DD, and store only zero-padded ISO text."
                ),
            },
            "code": {
                "title": "Month buckets, text order and day differences",
                "source": _CODE_DATES,
                "explanation": "On five orders the monthly buckets are March with 2 orders and 200, April with 2 and 95, and May with 1 and 210. date(..., 'start of month') turns 2024-03-20 into 2024-03-01. Sorting text puts '2024-9-01' after '2024-10-01', and strftime returns None for it. julianday differences give 47, 41, 71 and 28 days from signup to first order for customers 1 to 4. The half-open range finds the two orders placed in April, and the last line shows why BETWEEN fails with times: '2024-04-30 18:00' <= '2024-04-30' is False.",
            },
            "practice": [
                "In Exercise 1 of the build notebook, extend month_of to accept a 'T' between the date and the time, as in '2024-03-02T14:30:00', and confirm that SQLite's strftime accepts the same text.",
                "Count the shop's orders per weekday with strftime('%w', order_date), and name the weekdays that tie for the most orders.",
                "Rewrite WHERE order_date BETWEEN '2024-04-01' AND '2024-04-30' as a half-open range, and construct one timestamp that the two versions treat differently.",
            ],
        },
        # ── 11 ────────────────────────────────────────────────────────────────────
        {
            "title": "NULL semantics",
            "definition": "NULL represents an unknown value, so comparisons with it produce UNKNOWN and IS NULL or IS NOT NULL are needed to test it.",
            "application": "COALESCE substitutes a default so arithmetic stays defined, but that choice must be reported because it changes the denominator.",
            "pitfall": "Writing column != 'x' silently excludes NULL rows because the comparison is unknown for them.",
            "objectives": [
                "Evaluate AND, OR and NOT over TRUE, FALSE and UNKNOWN, and implement AND and OR as sql_and and sql_or in Step 2 of the build, next to the sql_not it provides.",
                "List where SQL treats two NULLs as the same (GROUP BY, DISTINCT, IS) and where it does not (=, joins, IN), and predict each result.",
                "Use COALESCE and NULLIF deliberately, and report how a substitution changes a count or an average.",
            ],
            "sections": [
                {
                    "title": "Three-valued logic",
                    "body": (
                        "NULL stands for a value that is missing or unknown, and SQL reasons about it consistently: if the answer would depend on the unknown value, the answer is UNKNOWN. Every comparison with a NULL is UNKNOWN, because 'is the unknown amount above 100?' cannot be settled. The logical operators follow from the same rule:"
                        "\n\n"
                        "- FALSE AND x is FALSE whatever x is, and TRUE OR x is TRUE whatever x is;"
                        "\n"
                        "- otherwise an UNKNOWN operand makes AND and OR UNKNOWN;"
                        "\n"
                        "- NOT UNKNOWN is UNKNOWN."
                        "\n\n"
                        "The clauses that filter, WHERE, HAVING, the ON of a join and the WHEN of a CASE, accept only TRUE. That is the asymmetry behind most NULL surprises: a condition and its negation can both reject a row. For Dev, whose city is NULL, city = 'Lisbon' is UNKNOWN and so is city != 'Lisbon', so Dev appears in neither result, and the two results together do not add up to the table. A CHECK constraint, by contrast, rejects a row only when its condition is FALSE, so an UNKNOWN passes."
                        "\n\n"
                        "Step 2 of the build implements this logic with None for UNKNOWN and checks all 9 combinations of two truth values against SQLite."
                    ),
                },
                {
                    "title": "Where NULLs are treated as the same",
                    "body": (
                        "SQL is not perfectly consistent about NULL, and the exceptions are worth memorising. In comparisons, joins and IN lists, NULL equals nothing, not even another NULL. But several operations need to decide whether two rows are the same, and for them two NULLs count as the same:"
                        "\n\n"
                        "- GROUP BY puts all the NULL keys into one group;"
                        "\n"
                        "- DISTINCT and UNION keep a single NULL;"
                        "\n"
                        "- ORDER BY sorts all the NULLs together, first or last."
                        "\n\n"
                        "COUNT(DISTINCT x), for its part, ignores NULLs entirely. For a comparison in which NULL should match NULL, the SQL standard provides IS NOT DISTINCT FROM, which is TRUE for two NULLs and FALSE for a NULL and a value. SQLite accepts that spelling and the shorter IS, so amount IS NOT 60 keeps the order with no amount while amount != 60 does not: 10 rows against 9 in the code below. This is the right tool for comparing two versions of a table, where a NULL in both should count as unchanged."
                        "\n\n"
                        "The build reflects both sides of the rule: sql_compare returns UNKNOWN for a NULL and hash_join skips NULL keys, while group_by uses a NULL as a dictionary key like any other value."
                    ),
                },
                {
                    "title": "COALESCE, NULLIF and the denominator",
                    "body": (
                        "COALESCE(a, b, ...) returns its first non-NULL argument, so COALESCE(city, '(unknown)') gives every customer a printable city, and COALESCE(SUM(amount), 0) turns the sum of nothing into 0. NULLIF(a, b) works the other way: it returns NULL when a equals b, and a otherwise. Its classic use is safe division, x / NULLIF(y, 0), which gives NULL when y is 0. SQLite already returns NULL for a division by zero, but PostgreSQL raises an error, so NULLIF makes the intent explicit and the query portable."
                        "\n\n"
                        "Every substitution is an analytical decision, because it changes what is counted. AVG(amount) over the shop's orders is 880 / 11 = 80.0, because the missing amount is left out. AVG(COALESCE(amount, 0)) is 880 / 12 = 73.33, because the missing amount now counts as a real order worth nothing. Both are legitimate answers to different questions: the first estimates the typical value of an order whose value is known, the second assumes that a missing value is a zero. Which one is right depends on why the value is missing, and the report must say which was used and how many values were substituted."
                        "\n\n"
                        "A useful habit is to report the number of NULLs beside every aggregate, COUNT(*) - COUNT(amount), so that a reader can see how much of a result rests on a substitution."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one filter, two complements",
                "body": (
                    "The question is 'how many customers are not in Lisbon?'. The shop has 8 customers: 3 in Lisbon, 2 in Porto, 1 in Faro and 2 with no city. WHERE city != 'Lisbon' returns 3 rows, Ben, Eva and Femi, and WHERE NOT (city = 'Lisbon') also returns 3, because NOT UNKNOWN is UNKNOWN. Together with the 3 Lisbon customers that accounts for 6 of the 8: the 2 customers without a city have vanished from both sides."
                    "\n\n"
                    "If the question means 'customers not known to be in Lisbon', the condition is city != 'Lisbon' OR city IS NULL, which returns 5; in SQLite, city IS NOT 'Lisbon' says the same in one comparison and also returns 5. Plain Python, where None != 'Lisbon' is True, returns 5 as well, which is why the build's sql_compare must return None for a NULL instead of using Python's !=."
                    "\n\n"
                    "The same choice appears with amounts. AVG(amount) is 80.0 over 11 known amounts, and AVG(COALESCE(amount, 0)) is 73.33 over 12. A safe report states both the rule and the count, for example: 'average of the 11 orders with a known amount: 80.0; 1 order has no amount'."
                ),
            },
            "code": {
                "title": "SQLite's own truth table, IS, COALESCE and NULLIF",
                "source": _CODE_NULLS,
                "explanation": "The nine rows reproduce the three-valued truth table from SQLite itself: for instance TRUE AND UNKNOWN is UNKNOWN, FALSE AND UNKNOWN is FALSE, and TRUE OR UNKNOWN is TRUE. NULL = NULL gives None, while NULL IS NULL gives 1. AVG(amount) is 80.0 against 73.3333 with COALESCE. amount != 60 counts 9 rows, and amount IS NOT 60 counts 10. SQLite returns None for 10.0 / 0 even without help; NULLIF gives the same None explicitly, as other databases need, and leaves 10.0 / 4 as 2.5.",
            },
            "practice": [
                "In Step 2 of the build notebook, write sql_is(a, b), a version of sql_compare('=', a, b) that treats two NULLs as equal like SQLite's IS, and check it against SELECT a IS b for every combination of 1, 2 and NULL.",
                "Run SELECT COUNT(*) FROM customers WHERE city = 'Lisbon' and the same query with city != 'Lisbon' on the shop data, and write the third query that makes the three counts add up to 8.",
                "A survey table has income NULL for people who declined to answer. Write two averages of income, explain what each assumes, and draft the sentence that reports them.",
            ],
            "build_step": 2,
        },
        # ── 12 ────────────────────────────────────────────────────────────────────
        {
            "title": "A full analytical query",
            "definition": "An analytical query combines filtering, joining, grouping, aggregation and ordering in a logical order: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.",
            "application": "Reading a long query in that order explains why a column alias works in ORDER BY but not in WHERE.",
            "pitfall": "Writing clauses in the order they appear on the page rather than the order they are evaluated leads to misplaced filters.",
            "objectives": [
                "Recite the logical order FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT and use it to explain which clauses can see aliases and aggregates.",
                "Turn a question into a query by fixing the population, the grain of the result and the output columns before writing any SQL.",
                "Parse a SELECT statement into a plan and execute it in logical order, as parse_select and execute do in Steps 8 and 9 of the build, and check the result with reconciliation queries.",
            ],
            "sections": [
                {
                    "title": "Written order and logical order",
                    "body": (
                        "A SELECT statement is written in one order and evaluated in another:"
                        "\n\n"
                        "    written:    SELECT, FROM, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT"
                        "\n"
                        "    evaluated:  FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT"
                        "\n\n"
                        "FROM and its joins build the rows; WHERE filters them; GROUP BY forms the groups and the aggregates are computed; HAVING filters the groups; SELECT computes and names the output columns; ORDER BY sorts; LIMIT cuts. Each clause sees only what the clauses before it have produced."
                        "\n\n"
                        "Most rules about what may appear where follow from this order. WHERE cannot use an aggregate, because the groups do not exist yet; HAVING can. ORDER BY can use an alias defined in SELECT, because SELECT has already run. In standard SQL, and in PostgreSQL, WHERE cannot use a SELECT alias, because SELECT has not run yet. SQLite is more lenient and accepts an alias in WHERE, as the code below shows with doubled > 300, so a query developed in SQLite may fail when it is moved to another database. The safe habit is to repeat the expression in WHERE, or to compute it in a CTE first."
                        "\n\n"
                        "The build's parser keeps the written order, refusing WHERE after ORDER BY, and its executor runs the logical order."
                    ),
                },
                {
                    "title": "From question to query",
                    "body": (
                        "A good analytical query starts on paper with three decisions. The population: which rows are in scope, for example paid orders from customers with a known identity in the first half of 2024. The grain of the result: one row per what, for example one row per city. And the output columns, each with a precise definition: number of customers, number of paying customers, paid revenue."
                        "\n\n"
                        "These decisions map onto clauses almost one to one. The population becomes FROM, the joins and WHERE; the grain becomes GROUP BY; the output columns become the SELECT list and its aggregates. The join type follows from the grain and the population: a city report that must list every city with customers, including a city where nobody has paid, needs a LEFT JOIN from customers to the paid totals, not an inner join from orders."
                        "\n\n"
                        "Writing the decisions down first also produces the checks you will need afterwards: the row count of the population, the number of groups, and the totals that the result must reconcile with. Building the query as a chain of CTEs, one per decision, keeps each of them visible in the final text, where a reviewer can compare them with the question."
                    ),
                },
                {
                    "title": "Checking the result",
                    "body": (
                        "A query that runs is not a query that is right, and the most valuable habit in analytical SQL is reconciliation: comparing the result with simpler queries whose answers you trust. Three checks catch most errors."
                        "\n\n"
                        "1. Totals. A sum over the result should equal the same sum computed directly from the source table with the same filter. If revenue per city adds up to less than total revenue, rows were lost, typically to an inner join or a NULL key; if it adds up to more, rows were duplicated by fan-out."
                        "\n"
                        "2. Counts. The number of output rows should equal the number of distinct key values in the population, and a report that claims to cover every customer should count as many customers as the customers table holds."
                        "\n"
                        "3. Spot checks. Pick one group, compute its numbers by hand from the raw rows, and compare."
                        "\n\n"
                        "When a check fails, run the CTEs one at a time and compare each row count with its prediction. The build applies the same idea on a larger scale: every query is compared with an independent engine, SQLite, as a bag of rows unless the order is fully determined, and 300 random queries search for the cases nobody thought to write down."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: paid revenue per city",
                "body": (
                    "The question: for every city with at least one customer, how many customers live there, how many have paid for something, and how much paid revenue do they bring? Population: all 8 customers, and the paid orders with a known customer, 7 of the 8 paid orders. Grain: one row per city, with the two customers without a city reported together as '(unknown)'. Output: customers, paying customers, paid revenue."
                    "\n\n"
                    "The query sums the paid orders per customer in a CTE, left-joins customers to it and groups by city. The result has 4 rows: Lisbon with 3 customers, all 3 paying, and revenue 560; Porto with 2 customers, 1 paying, and 80; '(unknown)' with 2 customers, 1 paying, and 60; and Faro with 1 customer, none paying, and 0. ORDER BY revenue DESC, city settles every position."
                    "\n\n"
                    "Now reconcile. The customer counts add up to 3 + 2 + 2 + 1 = 8, the number of rows in customers, so no customer was lost or duplicated. The revenue adds up to 560 + 80 + 60 + 0 = 700, which equals SUM(amount) over the paid orders with a known customer. All paid orders together total 725; the difference, 25, is the guest order, which the population excluded on purpose, and the report should say so."
                ),
            },
            "code": {
                "title": "A full analytical query with reconciliation checks",
                "source": _CODE_FULL_QUERY,
                "explanation": "The report has 4 rows: Lisbon (3 customers, 3 paying, 560), Porto (2, 1, 80), '(unknown)' (2, 1, 60) and Faro (1, 0, 0). The checks reconcile it: 8 customers in the report against 8 in the table, and revenue of 700 against 700 from the paid orders with a known customer, with the guest order's 25 excluded by design. The last line shows SQLite accepting the alias doubled in WHERE and returning one row, 420, from a query that PostgreSQL would reject.",
            },
            "practice": [
                "In Steps 8 and 9 of the build notebook, run parse_select on a query with GROUP BY, HAVING, ORDER BY and LIMIT, print the plan, and match each entry of the plan to the stage of the logical order that uses it.",
                "Write the city report for all orders instead of paid ones, reconcile its total with SUM(amount) over orders, and explain the difference of 25.",
                "Rewrite SELECT amount * 2 AS doubled FROM orders WHERE doubled > 300 in two different ways so that it runs on a database that follows the standard.",
            ],
            "build_step": 8,
        },
    ],
    "references": [
        {
            "title": "SQLite SQL language reference",
            "url": "https://www.sqlite.org/lang.html",
        },
        {
            "title": "PostgreSQL tutorial",
            "url": "https://www.postgresql.org/docs/current/tutorial.html",
        },
        {
            "title": "SQLBolt interactive SQL lessons",
            "url": "https://sqlbolt.com/",
        },
        {
            "title": "Use The Index, Luke! (free book on SQL performance)",
            "url": "https://use-the-index-luke.com/",
        },
    ],
    "capstone": {
        "title": "An analytical query from question to result",
        "brief": "Take a relational dataset with at least two related tables, write one analytical query that answers a stated business or research question, and defend every clause in it. Validate the result against a simpler check before reporting it.",
        "deliverables": [
            "The question, population, unit of observation and expected output columns",
            "A SQL script built from named CTEs with a comment on each step",
            "The query result and two sanity checks on row counts and totals",
            "A short interpretation that states what the result does not show",
        ],
        "rubric": [
            "The question maps to a defined population and grain",
            "Join type and keys preserve the intended rows without duplication",
            "NULL handling and filters are explicit",
            "The interpretation separates the query result from a causal claim",
        ],
    },
    "from_scratch": {
        "title": "Build a tiny relational engine checked against SQLite",
        "summary": (
            "You build a small relational engine in plain Python: tables as lists of rows, three-valued logic for NULL, selection and projection, sorting with LIMIT, aggregates and GROUP BY, nested-loop and hash joins, a parser for SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT, and an executor that runs the clauses in logical order, with every result checked against SQLite, which ships with Python."
            "\n\n"
            "Writing the operations yourself shows exactly why a comparison with NULL drops rows, why AND binds before OR, why a join can multiply rows and why a query runs in a different order from the one it is written in. You need basic Python (lists, tuples, dictionaries, loops and functions) and the lessons on SELECT, NULL, grouping and joins; nothing has to be installed."
        ),
        "notebook": {
            "path": "sql-for-data-science/build_from_scratch.ipynb",
            "title": "Build it from scratch: a tiny relational engine checked against SQLite",
            "description": "A guided notebook in nine steps with 22 functions to write, each checked against a hidden reference: keys and an SQLite oracle, three-valued logic and CASE, selection, sorting, aggregation, grouping, nested-loop and hash joins, a tokenizer and condition parser, and an executor that matches SQLite on 21 hand-written and 300 random queries.",
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "Relations, keys and a SQLite oracle",
                "goal": "Represent a table as a list of columns and a list of row tuples, test whether columns form a key, and compare a result with SQLite's as a bag of rows unless its order is fully determined.",
                "you_write": [
                    "is_key(table, key_columns)",
                    "same_rows(ours, theirs, ordered)",
                ],
                "check": "customer_id is a key of customers but not of orders, whose 12 rows come from 7 distinct customers plus one guest order with a NULL; same_rows accepts the same rows in another order only when ordered is False, and counts duplicates.",
            },
            {
                "title": "NULL and three-valued logic",
                "goal": "Give comparisons with NULL the value UNKNOWN (None), extend AND and OR to three truth values, and evaluate CASE as the first branch whose condition is TRUE.",
                "you_write": [
                    "sql_compare(op, left, right)",
                    "sql_and(a, b)",
                    "sql_or(a, b)",
                    "case_when(row, branches, default=None)",
                ],
                "check": "0 of the 9 truth-table rows disagree with SQLite; the amount bands split the 12 orders into 4 small, 4 medium and 4 large as SQLite's CASE does, the NULL amount of order 104 falls through to ELSE ('large'), and putting the broad branch first gives 8 medium and 4 large.",
            },
            {
                "title": "Selection and projection: WHERE and SELECT",
                "goal": "Keep the rows whose condition is TRUE and the columns a query names, and see how NULLs and the precedence of AND over OR change the rows that survive.",
                "you_write": [
                    "where(table, predicate)",
                    "project(table, names)",
                ],
                "check": "city != 'Lisbon' keeps 3 customers as SQLite does, where plain Python keeps 5; the AND/OR condition returns 8 rows without parentheses and 3 with them, matching SQLite both times.",
            },
            {
                "title": "ORDER BY and LIMIT",
                "goal": "Sort by several keys with independent directions using repeated stable sorts, place NULLs where SQLite does, and cut the result with LIMIT and OFFSET.",
                "you_write": [
                    "order_by(table, keys)",
                    "limit(table, count, offset=0)",
                ],
                "check": "The four largest orders are 105, 111, 101 and 103 (210, 150, 120 and 80), with 103 and 109 tied at 80, matching SQLite; in ascending order the NULL amount of order 104 comes first, then 108 (15) and 110 (25).",
            },
            {
                "title": "Aggregates",
                "goal": "Implement COUNT, SUM, AVG, MIN and MAX with SQL's NULL rules, and see why an average of group averages misleads.",
                "you_write": [
                    "aggregate(func, values)",
                ],
                "check": "Over the orders COUNT(*) is 12, COUNT(amount) 11, SUM 880, AVG 80.0, MIN 15 and MAX 210, matching SQLite; the mean of the four status averages is 61.40625, and dividing by every row gives 73.3333.",
            },
            {
                "title": "GROUP BY and HAVING",
                "goal": "Group rows with a dictionary of key tuples, compute the aggregates per group, return one row for an aggregate over no rows, and get HAVING by filtering the grouped relation.",
                "you_write": [
                    "group_by(table, keys, aggregates)",
                ],
                "check": "Customers per city are Lisbon 3, Porto 2, Faro 1 and NULL 2, as in SQLite; the paid totals above 100 are customers 3 (255), 1 (155) and 7 (150); with no matching rows the ungrouped query returns (0, None) and the grouped one returns no rows.",
            },
            {
                "title": "Joins: nested loop and hash",
                "goal": "Implement inner and left joins twice, by comparing every pair of rows and by building and probing a dictionary, and measure the difference in work.",
                "you_write": [
                    "nested_loop_join(left, right, left_key, right_key, kind=\"inner\")",
                    "hash_join(left, right, left_key, right_key, kind=\"inner\")",
                ],
                "check": "The inner join has 11 rows and the left join 12, with Hana padded with NULLs, as in SQLite; on 4,000 orders and 1,000 customers the nested loop compares 4,000,000 pairs against 5,000 steps for the hash join, and was more than 100 times slower in our run.",
            },
            {
                "title": "A mini SQL parser",
                "goal": "Cut SQL text into tokens with a regular expression, sort the tokens into clauses in their written order, and parse a condition into a tree by splitting at OR, then AND, then NOT.",
                "you_write": [
                    "tokenize(sql)",
                    "split_clauses(tokens)",
                    "parse_condition(tokens)",
                ],
                "check": "SELECT COUNT(*) AS n FROM orders WHERE amount >= 100 becomes 13 tokens; split_clauses rejects WHERE after ORDER BY; status = 'paid' OR status = 'pending' AND amount > 100 parses with OR at the top and the AND below it.",
            },
            {
                "title": "Running a query in logical order",
                "goal": "Evaluate a condition tree for one row with three-valued logic, and execute a parsed query in the order FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.",
                "you_write": [
                    "evaluate(node, row)",
                    "execute(query, tables)",
                ],
                "check": "The engine matches SQLite on 21 of 21 hand-written queries, joins included, and on 300 of 300 random single-table queries with seed 2027, where a two-valued evaluator returns the wrong rows for 44 of 169 WHERE queries.",
            },
        ],
        "outcome": "Your engine matched SQLite on all 21 hand-written queries, including inner, left and anti-joins, and on 300 of 300 random single-table queries (WHERE with NULLs, GROUP BY, ORDER BY and LIMIT) on a seed not used during development; a two-valued evaluator would have returned the wrong rows for 44 of the 169 random WHERE queries.",
    },
    "notebook_title": "SQL analysis lab",
}

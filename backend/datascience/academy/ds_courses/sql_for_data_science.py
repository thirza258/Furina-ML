"""Course 9: SQL for Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 9,
    "id": "sql-for-data-science",
    "title": "SQL for Data Science",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": (
        "SQL is the language of data that lives in a database, and most organisational "
        "analysis starts with a query. This course builds from single-table retrieval to "
        "joins, subqueries and common table expressions, with attention to the logical order "
        "in which a query is evaluated."
    ),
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
        (
            "The relational model",
            "The relational model represents data as relations of rows and columns, with keys identifying rows and foreign keys linking relations.",
            "Knowing which column is the primary key tells you what one row means before you count or join anything.",
            "Assuming a table has one row per customer when it has one row per order makes every later aggregate wrong.",
        ),
        (
            "SELECT and WHERE",
            "SELECT chooses columns and WHERE keeps the rows for which a condition evaluates to true.",
            "Projecting only the needed columns and filtering early reduces the data the database must process.",
            "Combining AND and OR without parentheses lets AND bind first and returns rows the question did not intend.",
        ),
        (
            "ORDER BY and LIMIT",
            "ORDER BY sorts the result by one or more expressions, and LIMIT returns only the first rows of that sorted result.",
            "ORDER BY date DESC LIMIT 10 retrieves the ten most recent records without transferring the full history.",
            "Applying LIMIT without ORDER BY returns an arbitrary set that can change between runs, so 'top ten' has no defined meaning.",
        ),
        (
            "Aggregates",
            "Aggregate functions such as COUNT, SUM, AVG, MIN and MAX collapse many rows into one summary value.",
            "COUNT(*) counts rows while COUNT(column) skips NULLs, a difference that matters when measuring completeness.",
            "Averaging group averages from groups of different sizes gives each group equal weight and misstates the overall mean.",
        ),
        (
            "GROUP BY and HAVING",
            "GROUP BY partitions rows into groups by key and computes aggregates within each, while HAVING filters the resulting groups.",
            "Grouping sales by region and month makes seasonal and regional differences visible in a single result.",
            "Selecting a non-aggregated column that is absent from GROUP BY returns an arbitrary value in databases that permit it.",
        ),
        (
            "Joins",
            "A join combines rows from two tables on a matching condition, with INNER, LEFT, RIGHT and FULL variants controlling the treatment of unmatched rows.",
            "A LEFT JOIN from customers to orders keeps customers with no orders, which an INNER JOIN would silently drop.",
            "Joining on a non-unique key duplicates rows and inflates SUM results without any error.",
        ),
        (
            "Subqueries",
            "A subquery is a query nested inside another, usable as a scalar value, an IN list or a derived table in FROM.",
            "A subquery can compute a per-customer total first, then filter customers above the overall average.",
            "A scalar subquery that returns more than one row raises an error at run time, so its cardinality must be guaranteed.",
        ),
        (
            "Common table expressions",
            "A common table expression names a subquery with WITH so that later parts of the same statement can reference it, and it can be recursive.",
            "Breaking a long analysis into named CTEs makes each step readable and independently checkable.",
            "Referring to a CTE from a later, separate statement fails because its scope is the single statement that defines it.",
        ),
        (
            "CASE expressions",
            "CASE evaluates conditions in order and returns the value of the first matching branch, with ELSE supplying the default.",
            "CASE turns numeric bands into labelled categories such as 'low', 'medium' and 'high' for grouped reporting.",
            "Ordering CASE branches from broad to narrow makes later, more specific branches unreachable.",
        ),
        (
            "Dates and times",
            "SQL date functions extract parts of a timestamp, truncate it to a period and add intervals, with names and behaviour varying by database.",
            "Truncating event timestamps to the month is the standard way to build a monthly time series.",
            "Storing dates as text makes comparisons sort '2024-10-01' before '2024-9-01' and blocks date arithmetic.",
        ),
        (
            "NULL semantics",
            "NULL represents an unknown value, so comparisons with it produce UNKNOWN and IS NULL or IS NOT NULL are needed to test it.",
            "COALESCE substitutes a default so arithmetic stays defined, but that choice must be reported because it changes the denominator.",
            "Writing column != 'x' silently excludes NULL rows because the comparison is unknown for them.",
        ),
        (
            "A full analytical query",
            "An analytical query combines filtering, joining, grouping, aggregation and ordering in a logical order: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.",
            "Reading a long query in that order explains why a column alias works in ORDER BY but not in WHERE.",
            "Writing clauses in the order they appear on the page rather than the order they are evaluated leads to misplaced filters.",
        ),
    ],
    "references": [
        {"title": "SQLite SQL language reference", "url": "https://www.sqlite.org/lang.html"},
        {"title": "PostgreSQL tutorial", "url": "https://www.postgresql.org/docs/current/tutorial.html"},
        {"title": "SQLBolt interactive SQL lessons", "url": "https://sqlbolt.com/"},
        {"title": "Use The Index, Luke! (free book on SQL performance)", "url": "https://use-the-index-luke.com/"},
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
    "notebook_title": "SQL analysis lab",
}

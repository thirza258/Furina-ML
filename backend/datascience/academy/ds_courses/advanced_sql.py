"""Course 15: Advanced SQL.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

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
        (
            "Window functions",
            "A window function computes a value over a set of rows related to the current row without collapsing those rows into a single output, using PARTITION BY to define groups and ORDER BY to define sequence.",
            "Ranking orders within each customer or comparing a transaction with the customer's average uses a window rather than a self-join.",
            "Adding a window function in the same SELECT as GROUP BY mixes two levels of aggregation unless the window is applied after grouping in a subquery.",
        ),
        (
            "Ranking",
            "ROW_NUMBER, RANK and DENSE_RANK assign positions within a window, differing in how they treat ties: row numbers are unique, rank leaves gaps, and dense rank does not.",
            "Selecting each customer's most recent order uses ROW_NUMBER partitioned by customer and ordered by order date descending, filtered in an outer query.",
            "Filtering on a window alias in the same WHERE clause fails because window functions are evaluated after WHERE, so the rank must be computed in a subquery or CTE.",
        ),
        (
            "Running totals",
            "A running total is a cumulative aggregate computed with SUM over an ORDER BY window whose default frame includes all rows from the partition start through the current row.",
            "Cumulative revenue by day, along with the share of the month's total reached so far, is computed with SUM over PARTITION BY month ORDER BY day.",
            "An ORDER BY without an explicit ROWS or RANGE frame yields a cumulative result, while omitting ORDER BY yields the partition total, so the intended frame must be stated.",
        ),
        (
            "CTEs and recursion",
            "A common table expression names a subquery for the duration of one statement with WITH, and a recursive CTE references itself through UNION ALL to walk a hierarchy or generate a sequence.",
            "A recursive CTE traverses an employee reporting hierarchy, while a plain CTE breaks a long query into readable stages that each can be inspected.",
            "A recursive CTE with no termination condition or with a cycle in the data runs until the database's recursion or memory limit, so depth or path tracking is required.",
        ),
        (
            "Query plans",
            "A query plan is the database's chosen execution tree of scans, joins, sorts and aggregations, and EXPLAIN shows its estimated cost and row counts.",
            "EXPLAIN ANALYZE on a slow report reveals whether the time goes to a sequential scan, a nested loop with a bad row estimate, or a large sort.",
            "Reading only the top-level cost hides a misestimated inner node whose actual rows differ from the estimate by orders of magnitude, which is usually the real cause.",
        ),
        (
            "Indexes",
            "An index is an auxiliary data structure, usually a B-tree, that lets the database find rows by key without scanning the whole table, at the cost of write amplification and storage.",
            "A composite index on customer_id and created_at supports both equality filtering by customer and an ordered range scan of that customer's recent orders.",
            "Wrapping an indexed column in a function such as lower(email) prevents the plain index from being used unless a matching expression index exists.",
        ),
        (
            "Joins at scale",
            "Join algorithms include nested loops, hash joins and merge joins, and the optimizer picks among them based on table sizes, sort order, indexes and available memory.",
            "Joining a large fact table to a small dimension usually favours a hash join with the dimension broadcast, while joining two large sorted tables can favour a merge join.",
            "Joining on columns with mismatched types or differing collations can force implicit casts and defeat indexes, turning a fast lookup into a full scan.",
        ),
        (
            "Analytical patterns",
            "Analytical SQL patterns are reusable query shapes such as gaps and islands, top-N per group, sessionisation and pivot-by-case that answer recurring business questions.",
            "Sessionising clickstream events accumulates a new-session flag whenever the gap from the previous event exceeds the inactivity threshold.",
            "Sessionising with a fixed time bucket instead of an inactivity gap splits one visit across buckets and merges unrelated visits at the boundary.",
        ),
        (
            "Date spines",
            "A date spine is a complete sequence of dates or periods joined to sparse event data so that periods with no activity appear as zeros rather than disappearing.",
            "A generate_series calendar left-joined to daily orders produces every day in the reporting window, including days with no orders.",
            "Grouping timestamps into months and joining to a date spine without aligning timezones can shift events into the adjacent period.",
        ),
        (
            "Cohort queries",
            "A cohort query groups entities by a shared starting event and tracks a metric across periods since that start, commonly used for retention analysis.",
            "Assigning each customer a first-purchase month and counting repeat purchases by months-since-first-purchase produces a retention triangle.",
            "Defining the cohort from all activity rather than from the first qualifying event lets returning customers re-enter later cohorts and overstates retention.",
        ),
        (
            "Query optimisation",
            "Query optimisation is the iterative process of measuring a query, identifying its dominant cost and changing the query, schema or statistics to reduce that cost.",
            "Replacing a correlated EXISTS with a join, adding a covering index and refreshing stale statistics are typical fixes for a report that times out.",
            "Adding indexes for every filter without measuring can slow writes and mislead the planner, so optimisation should follow an observed bottleneck.",
        ),
        (
            "Testing SQL",
            "Testing SQL means checking that a query returns the intended rows at the intended grain under edge cases such as duplicates, nulls, empty periods and boundary dates.",
            "A test fixture with known duplicates and null keys proves that a join preserves the claimed many-to-one relationship and that totals reconcile to a control query.",
            "Validating a query only on a clean sample misses duplicate-key inflation and null-propagation failures that appear on production data.",
        ),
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
}

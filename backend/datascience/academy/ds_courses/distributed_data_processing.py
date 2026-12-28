"""Course 45: Distributed Data Processing.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 45,
    "id": "distributed-data-processing",
    "title": "Distributed Data Processing",
    "level": "Expert",
    "track": "Data engineering",
    "description": (
        "How analytical workloads execute across many machines: partitioning, shuffles, joins and fault recovery "
        "in engines such as Spark. The course explains why a query that is fast on a laptop can fail at scale, and "
        "how to reason about cost, skew and correctness before running it."
    ),
    "prerequisites": [
        "SQL and Python data manipulation.",
        "Basic operating systems and file formats.",
        "Ability to read execution plans and logs.",
    ],
    "prerequisite_courses": [
        "sql-for-data-science",
        "python-for-data-science",
        "pandas-fundamentals",
    ],
    "outcomes": [
        "Explain partitioning, shuffles and stage boundaries in a distributed job",
        "Diagnose skew, spill and inefficient joins from execution metrics",
        "Choose file formats and join strategies for a workload",
        "Test distributed pipelines for correctness and reproducibility",
    ],
    "lesson_topics": [
        (
            "Partitioning",
            "Partitioning splits a dataset into independently processed chunks by hash, range or round-robin, and the partitioning key determines which operations remain local and which require data movement.",
            "Choosing a partition key that matches frequent joins or filters avoids repeated shuffles in large tables.",
            "Too many small partitions add scheduling overhead, while too few leave workers idle and concentrate memory pressure.",
        ),
        (
            "Shuffle",
            "A shuffle is an all-to-all redistribution of data by key across the network and disk, and it occurs at wide dependencies such as group-by, join and distinct.",
            "Understanding shuffle boundaries explains why a chain of transformations is split into stages and where spill and network cost arise.",
            "Shuffling a huge table before an early filter moves far more data than necessary, and the shuffle partition count silently determines task size.",
        ),
        (
            "Spark DataFrames",
            "A Spark DataFrame is a distributed, schema-aware table with lazy transformations and an optimizer that builds a physical plan from the logical plan.",
            "The DataFrame API lets analysts express joins and aggregations that Catalyst can optimise, unlike opaque Python user-defined functions.",
            "A Python UDF hides logic from the optimizer and serialises row by row, which can dominate runtime compared with built-in expressions.",
        ),
        (
            "Lazy evaluation",
            "Transformations in Spark are lazy: they build a directed acyclic graph of dependencies that is executed only when an action such as count, write or collect is called.",
            "Laziness allows the optimizer to combine filters, prune columns and choose join strategies before any data are read.",
            "Measuring runtime around transformations rather than actions misattributes cost, and calling collect on a large result defeats the purpose of distribution.",
        ),
        (
            "Broadcast joins",
            "A broadcast join replicates a small table to every executor and joins it against each partition of the large table, eliminating the shuffle of the large side.",
            "It is the right choice for dimension tables that fit comfortably in executor memory, such as product or region lookups.",
            "Broadcasting a table that exceeds the configured threshold can cause out-of-memory failures, and the planner's estimate may be wrong when statistics are stale.",
        ),
        (
            "Skew handling",
            "Skew occurs when a few join or aggregation keys hold a disproportionate share of rows, so one task processes far more data than its peers and becomes the stage bottleneck.",
            "Salting hot keys, splitting the skewed side or enabling adaptive skew-join handling balances the work across tasks.",
            "Increasing the partition count does not fix skew when a single key remains indivisible, and disabling skew handling to simplify the plan can turn a slow job into a failing one.",
        ),
        (
            "Fault tolerance",
            "Distributed engines recover from executor failure by recomputing lost partitions from lineage, or by reading checkpoints when lineage is too long or nondeterministic.",
            "Lineage makes a job resilient without replicating every intermediate result, while checkpointing limits recovery cost for iterative algorithms.",
            "Recomputation is only correct if transformations are deterministic, and a nondeterministic UDF or random split can produce different results after a failure.",
        ),
        (
            "Data locality",
            "Data locality describes whether a task reads data on the same node, the same rack or over the network, and schedulers trade waiting time against locality when placing tasks.",
            "Co-locating storage and compute, and partitioning tables on common filters, reduces network traffic for repeated queries.",
            "Forcing maximum locality with long scheduling delays can leave the cluster idle, and cloud object stores make true node locality rare.",
        ),
        (
            "Columnar formats",
            "Columnar formats such as Parquet and ORC store values by column, compress homogeneous data efficiently and support predicate and projection pushdown.",
            "Analytical queries that touch a few columns read far less data from columnar files than from row-oriented CSV or JSON.",
            "Writing many tiny files creates metadata and task overhead, and schema evolution in columnar files must be handled explicitly to avoid silent nulls.",
        ),
        (
            "Distributed SQL",
            "Distributed SQL engines plan a query into scans, joins, aggregations and exchanges, and the plan's join order and exchange placement determine most of its cost.",
            "Understanding the physical plan lets an analyst rewrite a query or add a statistic that changes a nested-loop join into a hash join.",
            "Trusting a SQL engine to choose the best plan without current statistics can produce a catastrophic join order that is invisible in the query text.",
        ),
        (
            "Cost models",
            "A cost model estimates cardinalities and per-operator costs from table and column statistics, and the optimizer uses those estimates to compare plans.",
            "Accurate statistics after large loads and partitions let the optimizer choose broadcast, sort-merge or shuffled hash joins sensibly.",
            "Stale or missing statistics make cardinality estimates wrong by orders of magnitude, and the resulting plan can be far worse than a hand-written alternative.",
        ),
        (
            "Testing distributed jobs",
            "Testing a distributed job requires small deterministic inputs, assertions on schema and row counts, checks for duplicate and missing keys, and a local or single-partition run before scaling.",
            "These tests catch join fan-out, null handling and nondeterministic ordering before an expensive cluster run.",
            "Comparing only aggregate totals can hide duplicated rows, and a job that passes on a uniform sample may fail on the skewed production distribution.",
        ),
    ],
    "references": [
        {"title": "Apache Spark documentation", "url": "https://spark.apache.org/docs/latest/"},
        {"title": "Spark SQL performance tuning guide", "url": "https://spark.apache.org/docs/latest/sql-performance-tuning.html"},
        {"title": "Resilient Distributed Datasets (free paper)", "url": "https://www.usenix.org/system/files/conference/nsdi12/nsdi12-final138.pdf"},
        {"title": "Apache Parquet documentation", "url": "https://parquet.apache.org/docs/"},
    ],
    "capstone": {
        "title": "A query that scales",
        "brief": "Take a slow multi-table analytical query, inspect its physical plan and stage metrics, then improve it through partitioning, broadcast or skew handling, documenting each change and its measured effect on shuffle volume and runtime.",
        "deliverables": [
            "The original query, plan and baseline metrics",
            "A sequence of optimisations with before-and-after measurements",
            "A correctness test that the optimised result matches the baseline",
            "A short guide to the decisions another analyst can reuse",
        ],
        "rubric": [
            "Diagnosis is based on metrics, not guesswork",
            "Each optimisation is isolated and measured",
            "Correctness is verified after optimisation",
            "The final design is justified against alternatives",
        ],
    },
    "notebook_title": "Distributed processing at scale",
}

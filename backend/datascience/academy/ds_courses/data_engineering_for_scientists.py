"""Course 47: Data Engineering for Scientists.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 47,
    "id": "data-engineering-for-scientists",
    "title": "Data Engineering for Scientists",
    "level": "Expert",
    "track": "Data engineering",
    "description": (
        "The infrastructure that makes scientific data usable by a team over years: lakes and lakehouse table "
        "formats, orchestration, lineage, schema evolution, quality contracts and access control. The course "
        "treats reproducibility and cost as engineering requirements rather than afterthoughts."
    ),
    "prerequisites": [
        "SQL, Python and file-format experience.",
        "Distributed Data Processing or equivalent.",
        "Familiarity with version control and command-line tools.",
    ],
    "prerequisite_courses": [
        "distributed-data-processing",
        "sql-for-data-science",
        "data-cleaning",
        "python-for-data-science",
    ],
    "outcomes": [
        "Design a lakehouse layout with transactional table formats",
        "Specify orchestration, lineage and quality contracts for a pipeline",
        "Plan schema evolution and access control without breaking consumers",
        "Estimate cost and write an incident response plan",
    ],
    "lesson_topics": [
        (
            "Data lakes",
            "A data lake stores raw and processed files in cheap object storage with schema applied on read, so it accepts diverse data without an upfront warehouse model.",
            "It gives a team one repository for logs, images, exports and experimental data that can be queried by multiple engines.",
            "Without cataloguing, ownership and retention rules, a lake becomes a swamp of duplicated and undocumented files.",
        ),
        (
            "Lakehouse architecture",
            "A lakehouse adds ACID transactions, cataloguing and warehouse-style metadata on top of object storage, combining cheap storage with reliable table semantics.",
            "It lets scientific teams run SQL and DataFrame workloads over the same governed tables without copying data into a separate warehouse.",
            "Calling a collection of Parquet files a lakehouse without a transactional table layer leaves readers exposed to partial writes and inconsistent snapshots.",
        ),
        (
            "Table formats",
            "Table formats such as Delta Lake and Apache Iceberg maintain a transaction log and snapshot metadata over data files, enabling atomic commits, time travel and concurrent readers.",
            "They support reproducible analysis against a snapshot identifier and safe backfills that replace partitions atomically.",
            "The log and the data files must be maintained together, and deleting old files without respecting snapshot retention breaks time travel and concurrent queries.",
        ),
        (
            "Orchestration",
            "An orchestrator schedules tasks as a dependency graph, handles retries and backfills and records run status and parameters.",
            "Airflow, Dagster and Prefect coordinate ingestion, transformation and validation steps that must run in a defined order.",
            "Retrying a task that is not idempotent duplicates data, and a backfill that ignores downstream dependencies produces inconsistent tables.",
        ),
        (
            "Lineage",
            "Lineage records which inputs, code and jobs produced an output, ideally at column granularity, so impact and provenance can be traced.",
            "It answers what breaks if a source column changes and which dataset version a published figure used.",
            "A lineage graph built only from table names misses column-level changes, and stale lineage is worse than none because it invites false confidence.",
        ),
        (
            "Schema evolution",
            "Schema evolution adds, renames, widens or drops columns under compatibility rules, and the table format and consumers must agree on whether old readers can still read new data.",
            "It lets a producer add a measurement without rewriting history or breaking dashboards.",
            "Dropping or retyping a column in place can silently turn values into nulls, and renaming without updating downstream contracts breaks consumers at read time.",
        ),
        (
            "Data quality contracts",
            "A data quality contract is an explicit, tested agreement between producer and consumer covering schema, nullability, ranges, uniqueness, freshness and acceptable failure behaviour.",
            "Contracts turn tacit expectations into automated checks that stop a pipeline before bad data reaches a model or report.",
            "A contract that checks only row counts misses distribution shift, and checks run after publication cannot prevent downstream contamination.",
        ),
        (
            "Governance",
            "Governance assigns ownership, classification, retention and permitted use to datasets, with audit trails for access and change.",
            "It makes sensitive data discoverable with its restrictions attached, rather than relying on informal knowledge.",
            "Governance that exists only as a policy document without enforcement degrades into a catalogue of intentions.",
        ),
        (
            "Access control",
            "Access control grants or denies access by role, attribute or row and column policy, following least privilege and separating production from exploratory permissions.",
            "Row-level and column-level policies let a team share a table while protecting identifiers or restricting regions.",
            "Granting broad table access and relying on analysts to filter sensitive columns is not access control, and stale permissions accumulate silently.",
        ),
        (
            "Reproducibility",
            "Reproducibility in a data platform means a result can be regenerated from a recorded snapshot, code revision, parameters and environment, not merely from the latest table.",
            "Pinning snapshot IDs and container images lets a reviewer rerun an analysis after upstream data have changed.",
            "Querying 'latest' in a published analysis makes the result unreproducible as soon as the next load arrives.",
        ),
        (
            "Cost",
            "Platform cost comes from storage, compute, egress and metadata operations, and it is driven by file sizes, partitioning, scan volume and idle clusters.",
            "Compacting small files, pruning partitions and choosing the right compute size reduce cost without changing results.",
            "Optimising only storage price ignores repeated full scans, which usually dominate the bill for analytical workloads.",
        ),
        (
            "Incident response",
            "Incident response for data pipelines detects a failure, triages its scope, stops or isolates bad outputs, communicates impact and records a blameless postmortem with corrective actions.",
            "A freshness alert and a documented rollback to the last good snapshot limit harm when a source or transformation breaks.",
            "Deleting or overwriting the evidence during recovery prevents a root-cause analysis, and a postmortem that names individuals rather than system causes repeats the failure.",
        ),
    ],
    "references": [
        {"title": "Delta Lake protocol specification", "url": "https://github.com/delta-io/delta/blob/master/PROTOCOL.md"},
        {"title": "Apache Iceberg specification", "url": "https://iceberg.apache.org/spec/"},
        {"title": "OpenLineage specification", "url": "https://openlineage.io/docs/"},
        {"title": "Apache Airflow documentation", "url": "https://airflow.apache.org/docs/"},
    ],
    "capstone": {
        "title": "A governed scientific data platform",
        "brief": "Design and implement a small lakehouse for a research group, with ingestion orchestration, snapshot-based reproducibility, column-level lineage, quality contracts and role-based access, then estimate its monthly cost and write an incident runbook.",
        "deliverables": [
            "A table-format layout with partitioning and retention policy",
            "An orchestrated pipeline with idempotent tasks and backfills",
            "Quality contract tests and a lineage graph",
            "A cost estimate and an incident response runbook",
        ],
        "rubric": [
            "Storage, table format and partitioning choices are justified",
            "Reproducibility is demonstrated from a snapshot",
            "Contracts and access controls are enforced, not described",
            "Cost and failure modes are quantified",
        ],
    },
    "notebook_title": "Building a governed data platform",
}

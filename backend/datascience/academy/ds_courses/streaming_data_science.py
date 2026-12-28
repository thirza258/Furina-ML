"""Course 46: Streaming Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 46,
    "id": "streaming-data-science",
    "title": "Streaming Data Science",
    "level": "Expert",
    "track": "Data engineering",
    "description": (
        "Analysis of unbounded data under latency and memory constraints: event-time processing, watermarks, "
        "windows, online statistics and approximate algorithms. The course also covers the operational "
        "properties that make a streaming result trustworthy, including exactly-once semantics, backpressure, "
        "state management and monitoring."
    ),
    "prerequisites": [
        "SQL and Python data processing.",
        "Distributed Data Processing or equivalent.",
        "Basic probability and statistics.",
    ],
    "prerequisite_courses": [
        "distributed-data-processing",
        "sql-for-data-science",
        "probability-fundamentals",
    ],
    "outcomes": [
        "Design event-time windows and watermark policies for late data",
        "Compute statistics incrementally without unbounded memory",
        "Choose approximate algorithms with quantified error",
        "Monitor freshness, lag and state growth in a streaming job",
    ],
    "lesson_topics": [
        (
            "The stream model",
            "A stream is an unbounded, possibly out-of-order sequence of events processed incrementally, so an algorithm must bound its memory and cannot revisit earlier events unless it persists state.",
            "Clickstreams, sensor feeds and transaction logs are analysed as streams when waiting for a complete batch would make the result useless.",
            "Treating a stream as a small batch by buffering everything defeats the latency goal and eventually exhausts memory.",
        ),
        (
            "Event time versus processing time",
            "Event time is when an event occurred, processing time is when it is observed, and the difference includes network delay, queueing and clock skew.",
            "Event-time windows answer business questions about when activity happened, while processing-time windows measure the pipeline itself.",
            "Computing a daily revenue window in processing time silently moves late-arriving transactions into the wrong day.",
        ),
        (
            "Watermarks",
            "A watermark is an estimate that no events older than a given timestamp will arrive, used to decide when a window is complete and state can be released.",
            "Heuristic, bounded-out-of-orderness watermarks trade latency against completeness for event-time aggregations.",
            "A watermark is a heuristic rather than a guarantee, and dropping everything below it without recording late arrivals hides data loss.",
        ),
        (
            "Windows",
            "Windows group events into finite scopes: tumbling windows do not overlap, sliding windows overlap by a fixed step and session windows merge on inactivity gaps.",
            "The window type determines whether a metric is a disjoint period total, a moving average or a user-session measure.",
            "Overlapping sliding windows double-count events if an analyst sums window totals, and session windows require a keyed state with a timeout policy.",
        ),
        (
            "Online statistics",
            "Online statistics update a summary with each event, using numerically stable recurrences such as Welford's algorithm for mean and variance, or exponentially weighted moving averages when recency matters.",
            "They support live dashboards and drift detection without storing the full history.",
            "The naive variance update subtracts two large nearly equal quantities and loses precision, and a fixed learning rate tracks drift but never averages away noise.",
        ),
        (
            "Approximate algorithms",
            "Approximate algorithms trade exactness for bounded memory: HyperLogLog estimates cardinality, count-min sketches estimate frequencies and t-digest estimates quantiles, each with a stated error guarantee.",
            "They make high-cardinality monitoring feasible, such as unique users or 99th-percentile latency over a stream.",
            "Approximate estimates must not be used for billing or auditing without accounting for their error, and merging sketches can widen error beyond the single-sketch bound.",
        ),
        (
            "Exactly-once semantics",
            "Exactly-once processing means each input event affects the output once despite retries or failures, achieved through checkpointed source offsets, deterministic state updates and transactional or idempotent sinks.",
            "It is required for financial ledgers, billing and any pipeline where duplicate records change the answer.",
            "Exactly-once is an end-to-end property: a replayable source with a nontransactional sink yields duplicates no matter what the engine claims.",
        ),
        (
            "Backpressure",
            "Backpressure is the mechanism by which a slow downstream operator signals upstream producers to reduce their rate, preventing unbounded queue growth.",
            "It protects a pipeline during traffic spikes or a slow external service, at the cost of increased latency.",
            "Increasing buffer sizes to suppress backpressure only postpones the failure and raises end-to-end latency.",
        ),
        (
            "State stores",
            "A state store persists keyed operator state, such as running aggregates or session buffers, and may be held in memory, on local disk or in a changelog for recovery.",
            "It enables joins, deduplication and sessionisation that require remembering earlier events per key.",
            "State without a time-to-live grows forever as new keys arrive, and a state store that is not checkpointed loses its contents on failure.",
        ),
        (
            "Monitoring streaming analyses",
            "Streaming monitoring tracks consumer lag, watermark delay, late-event counts, throughput, checkpoint duration and state size, because correctness degrades before a job visibly fails.",
            "A dashboard that alerts on growing lag and watermark delay catches freshness problems before downstream reports are wrong.",
            "Monitoring only CPU and memory misses the characteristic failures of streaming jobs, which are lag, stale watermarks and unbounded state.",
        ),
    ],
    "references": [
        {"title": "The Dataflow Model (free Google Research paper)", "url": "https://research.google/pubs/pub43864/"},
        {"title": "Apache Flink documentation", "url": "https://nightlies.apache.org/flink/flink-docs-stable/"},
        {"title": "Apache Kafka documentation", "url": "https://kafka.apache.org/documentation/"},
        {"title": "Apache Beam documentation", "url": "https://beam.apache.org/documentation/"},
    ],
    "capstone": {
        "title": "An event-time pipeline with measured error",
        "brief": "Build a streaming aggregation over a public event feed, inject late and duplicate events, and measure how watermark policy, window type and approximate data structures affect freshness and accuracy against an exact batch recomputation.",
        "deliverables": [
            "A pipeline with documented event-time and watermark semantics",
            "A fault-injection test covering late and duplicated events",
            "A comparison of streaming results with exact batch results",
            "A monitoring panel for lag, watermark delay and state size",
        ],
        "rubric": [
            "Event-time and processing-time choices are justified",
            "Approximation error is measured, not ignored",
            "Failure and replay behaviour is tested",
            "Monitoring covers the failure modes that matter",
        ],
    },
    "notebook_title": "Streaming analysis and its limits",
}

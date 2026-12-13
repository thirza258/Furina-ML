"""Course specs 13-24: the intermediate level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.
"""

from __future__ import annotations

SPECS = [
    {
        "number": 13,
        "id": "advanced-python-for-data-analysis",
        "title": "Advanced Python for Data Analysis",
        "level": "Intermediate",
        "track": "Programming",
        "description": (
            "Move beyond notebook cells that work once: write Python that is readable, testable and efficient "
            "on real analysis workloads. The course covers the language features analysts rely on when code must "
            "be shared, reviewed and rerun, and it ends by packaging a small analysis library."
        ),
        "prerequisites": [
            "Python Programming for Data Science or equivalent.",
            "NumPy Fundamentals or equivalent.",
        ],
        "prerequisite_courses": ["python-for-data-science", "numpy-fundamentals"],
        "outcomes": [
            "Write comprehensions and generators that process large inputs without loading everything into memory",
            "Use decorators, context managers and dataclasses to structure reusable analysis code",
            "Apply type hints and functional helpers to make data code easier to check and review",
            "Profile a slow analysis and package the result as an installable, tested module",
        ],
        "lesson_topics": [
            (
                "Comprehensions and generator expressions",
                "A comprehension builds a list, set or dictionary from an iterable in a single expression, while a generator expression produces values lazily through the same syntax with parentheses.",
                "Use a list comprehension to derive a clean column from raw records, and a generator expression when reading a large file line by line so memory stays bounded.",
                "Reusing an exhausted generator expression after it has been consumed returns nothing, which often appears as mysteriously empty output in a pipeline.",
            ),
            (
                "Iterators and the iteration protocol",
                "An iterator is an object that returns its next item from __next__ and raises StopIteration when exhausted, and every for loop relies on this protocol.",
                "Streaming database rows or log lines as iterators lets an analysis process inputs larger than memory without materialising a full list.",
                "Mutating a list while iterating over it shifts later elements and silently skips records, so collect changes and apply them after the loop.",
            ),
            (
                "Decorators",
                "A decorator is a callable that takes a function and returns a wrapper, usually to add logging, timing, caching or retry behaviour without editing the function body.",
                "A retry decorator around an API client centralises backoff policy, and a timing decorator records how long each data-loading step takes.",
                "A decorator without functools.wraps loses the original name, docstring and signature, which breaks introspection, documentation and some frameworks.",
            ),
            (
                "Context managers",
                "A context manager defines __enter__ and __exit__ and guarantees that cleanup runs when a with block ends, whether normally or through an exception.",
                "Use a context manager for database connections, temporary files and timing blocks so resources are released even when a query fails.",
                "Assuming a context manager suppresses exceptions by default is wrong, because suppression requires __exit__ to return True explicitly.",
            ),
            (
                "Type hints for analysis code",
                "Type hints annotate expected argument and return types for readers and static checkers but are not enforced by the Python interpreter at runtime.",
                "Annotating the boundary functions of an analysis package catches wrong argument order and Optional handling errors before a notebook run.",
                "An annotation such as list[int] does not convert values, so data read as strings still behave as strings until explicitly parsed.",
            ),
            (
                "Dataclasses for structured records",
                "The dataclass decorator generates __init__, __repr__ and equality methods from annotated fields, reducing boilerplate for small structured records.",
                "A frozen dataclass is a clear container for analysis parameters or a validated row record passed between pipeline stages.",
                "A mutable default such as a list must use field(default_factory=list), because a shared default object would be reused across instances.",
            ),
            (
                "Functional helpers",
                "Functions such as map, filter, functools.partial and itertools.groupby compose transformations without writing explicit loops.",
                "itertools.groupby efficiently aggregates sorted event logs, and partial fixes configuration arguments so a processing function can be reused.",
                "itertools.groupby only groups adjacent equal keys, so input must be sorted by the key or one group will appear several times.",
            ),
            (
                "Vectorised thinking",
                "Vectorised thinking replaces row-by-row logic with whole-column operations that pandas or NumPy execute in compiled code.",
                "Expressing a revenue calculation as column arithmetic rather than DataFrame.apply(axis=1) can turn a minutes-long job into seconds.",
                "DataFrame.apply with axis=1 still runs a Python function per row, so calling it vectorised hides a slow loop rather than removing it.",
            ),
            (
                "Profiling analysis code",
                "Profiling measures where a program spends time or memory so optimisation targets the actual bottleneck rather than a guessed one.",
                "cProfile identifies the function consuming most runtime, and line_profiler narrows a slow pandas helper to the exact line.",
                "Timing a single run without warm-up or repeats captures noise and can rank a fast function above a slower one.",
            ),
            (
                "Packaging reusable analysis code",
                "Packaging turns analysis code into an installable module with declared dependencies, tests and a stable import path.",
                "A small package with a pyproject.toml lets several notebooks and a scheduled job share the same cleaning logic instead of copying cells.",
                "Relying on the notebook working directory for imports breaks as soon as the code runs from a scheduler or another machine.",
            ),
        ],
        "references": [
            {"title": "Python functional programming HOWTO", "url": "https://docs.python.org/3/howto/functional.html"},
            {"title": "Python typing documentation", "url": "https://docs.python.org/3/library/typing.html"},
            {"title": "Python dataclasses documentation", "url": "https://docs.python.org/3/library/dataclasses.html"},
            {"title": "Python Packaging User Guide", "url": "https://packaging.python.org/en/latest/tutorials/packaging-projects/"},
        ],
        "capstone": None,
        "notebook_title": "Reusable analysis code",
    },
    {
        "number": 14,
        "id": "advanced-pandas",
        "title": "Advanced Pandas",
        "level": "Intermediate",
        "track": "Programming",
        "description": (
            "Pandas is easy to use and easy to misuse; this course covers the operations that separate a quick "
            "summary from a reliable analysis. MultiIndex selection, groupby semantics, reshaping, windows, "
            "categoricals, time handling and merge validation are practised on realistic tables, with memory "
            "and performance treated as part of correctness."
        ),
        "prerequisites": [
            "NumPy Fundamentals or equivalent.",
            "Pandas Fundamentals or equivalent.",
        ],
        "prerequisite_courses": ["numpy-fundamentals", "pandas-fundamentals"],
        "outcomes": [
            "Slice and aggregate a MultiIndex table without losing track of the observation level",
            "Choose between apply, transform and aggregation and predict the resulting shape",
            "Reshape, pivot and window data while preserving index, dtype and missing-value behaviour",
            "Diagnose a suspicious merge and reduce a large table's memory use",
        ],
        "lesson_topics": [
            (
                "MultiIndex construction and access",
                "A MultiIndex is a hierarchical row or column index with named levels that supports grouping and selection across several keys.",
                "A sales table indexed by region and month allows .xs to extract one region and groupby(level=...) to aggregate across months.",
                "Slicing a MultiIndex with .loc requires sorted levels or an explicit sort_index call, otherwise partial lookups raise or return unexpected rows.",
            ),
            (
                "Label and positional indexing",
                "loc selects by index and column labels, iloc selects by integer position, and at and iat provide scalar fast paths.",
                "loc with a boolean mask is the safe way to update rows, and iloc is appropriate when position is the only reliable identifier.",
                "Chained assignment such as df[df.a > 0]['b'] = 0 can modify a copy and leave the original unchanged, so use a single loc call.",
            ),
            (
                "GroupBy apply",
                "groupby(...).apply passes each group as a DataFrame or Series to a function and combines the returned objects into a result.",
                "A custom regression slope or data-quality check per store is naturally expressed as a groupby-apply when no built-in aggregation exists.",
                "A function that returns a Series with the original index can cause pandas to align and reshape results unexpectedly, creating duplicate or missing rows.",
            ),
            (
                "Transformations within groups",
                "groupby(...).transform returns a result aligned to the original row index, which makes it suitable for broadcasting a group-level value back to every row.",
                "Dividing each customer's spend by that customer's total uses transform to compute a within-customer share without a separate merge.",
                "Using apply for a task that needs row-aligned output forces an extra join and risks dropping the index, while transform handles it directly.",
            ),
            (
                "Aggregation pipelines",
                "An aggregation pipeline applies several functions to selected columns and names the outputs in one groupby call.",
                "Named aggregation with agg(revenue_sum=('revenue', 'sum'), orders=('order_id', 'nunique')) produces a clean report table in one pass.",
                "Reusing the same output name for two aggregations overwrites one silently, and aggregating a string column with sum concatenates text instead of counting.",
            ),
            (
                "Pivoting tables",
                "pivot reshapes long data into a matrix of index and column labels, while pivot_table also aggregates duplicate combinations.",
                "A month-by-segment revenue matrix for a report is built with pivot_table and an explicit sum aggregation.",
                "pivot raises when an index-column pair repeats, and pivot_table silently averages duplicates unless the aggregation is stated explicitly.",
            ),
            (
                "Reshaping between wide and long",
                "melt converts columns into key-value rows, and stack and unstack move data between index levels and columns.",
                "Plotting libraries and groupby usually expect long data, so melt is used before faceting a wide monthly table.",
                "stack drops missing values by default, which changes row counts and can make a complete table look sparse unless dropna=False is set.",
            ),
            (
                "Window operations",
                "rolling, expanding and exponentially weighted windows compute statistics over a moving or cumulative subset of ordered rows.",
                "A seven-day rolling average smooths daily demand, and an expanding maximum tracks a customer's cumulative record high.",
                "rolling uses a window-sized default min_periods, so the first rows are missing unless min_periods is set deliberately.",
            ),
            (
                "Categorical data type",
                "The categorical dtype stores repeated string values as integer codes plus a level table, optionally with an explicit order.",
                "Low-cardinality columns such as country or plan tier save memory and preserve a defined display order in groupby and charts.",
                "Comparing a categorical column with a plain string that is not one of its categories produces all-False results rather than an error.",
            ),
            (
                "Time-based operations",
                "Datetime conversions, timezone handling, resampling and date offsets let pandas aggregate and align observations on a defined time grid.",
                "resample('MS').sum() converts transaction timestamps into monthly revenue, and tz_localize prevents daylight-saving collisions.",
                "Mixing timezone-aware and timezone-naive timestamps raises errors or shifts results, and dayfirst misparses ambiguous dates such as 03/04/2024.",
            ),
            (
                "Merging strategies",
                "A merge combines rows from two tables on shared keys using inner, left, right, outer or cross semantics, with validation options for key relationships.",
                "Enriching transactions with a customer dimension uses a left join plus validate='many_to_one' to prove each transaction matches at most one customer.",
                "Duplicate keys on the right table multiply rows without warning, inflating totals unless validate or a deduplication step catches it.",
            ),
            (
                "Performance and memory",
                "Pandas performance depends on dtypes, copies, row-wise Python calls and memory layout more than on the number of lines of code.",
                "Converting object strings to category, downcasting floats and reading only needed columns can cut a large table's memory use severalfold.",
                "Iterating with iterrows creates a Series per row and is dramatically slower than column arithmetic or itertuples.",
            ),
        ],
        "references": [
            {"title": "pandas GroupBy user guide", "url": "https://pandas.pydata.org/docs/user_guide/groupby.html"},
            {"title": "pandas reshaping and pivot user guide", "url": "https://pandas.pydata.org/docs/user_guide/reshaping.html"},
            {"title": "pandas window operations user guide", "url": "https://pandas.pydata.org/docs/user_guide/window.html"},
            {"title": "pandas merge, join and concatenate user guide", "url": "https://pandas.pydata.org/docs/user_guide/merging.html"},
        ],
        "capstone": None,
        "notebook_title": "Advanced pandas transformations",
    },
]
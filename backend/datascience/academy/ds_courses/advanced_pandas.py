"""Course 14: Advanced Pandas.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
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
}

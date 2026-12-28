"""Course 7: pandas Fundamentals.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 7,
    "id": "pandas-fundamentals",
    "title": "pandas Fundamentals",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "pandas is the workhorse library for tabular analysis in Python, and most of this "
        "platform's notebooks pass through it. This course teaches the core objects, the "
        "operations that answer everyday questions, and the habits that keep a table "
        "trustworthy from load to output."
    ),
    "prerequisites": [
        "Python Programming for Data Science or equivalent.",
        "Familiarity with NumPy arrays and basic file handling.",
    ],
    "prerequisite_courses": ["python-for-data-science", "numpy-fundamentals"],
    "outcomes": [
        "Load delimited, spreadsheet and JSON data with explicit types and missing-value rules",
        "Select, filter and sort a DataFrame without silent copy or alignment errors",
        "Summarise tables with groupby and combine them with validated joins",
        "Write a reproducible cleaning workflow from raw input to checked output",
    ],
    "lesson_topics": [
        (
            "Series and DataFrame",
            "A Series is a one-dimensional labelled array and a DataFrame is a two-dimensional table of Series sharing an index, with column labels naming the variables.",
            "Representing an imported table as a DataFrame lets you align values by label rather than by physical position when columns are reordered.",
            "Assuming a DataFrame's integer index is a row identifier breaks after filtering, because the index keeps its original labels and leaves gaps.",
        ),
        (
            "Loading data",
            "pandas reads delimited text, spreadsheets, JSON and database results into a DataFrame, inferring column types from the first rows.",
            "Passing dtype, na_values and parse_dates explicitly at load time prevents costly repairs and ambiguous blanks later in the pipeline.",
            "Letting type inference run unchecked can turn an identifier column of digits into integers and strip its leading zeros.",
        ),
        (
            "Selecting rows and columns",
            "Square brackets, .loc and .iloc select data by label, position or boolean condition, and each follows different rules.",
            "Using .loc for label-based selections keeps code correct when a filter changes row order.",
            "Chained assignment such as df[df.a > 0]['b'] = 0 targets a temporary object, so it warns or does nothing depending on pandas' copy mode.",
        ),
        (
            "Filtering",
            "A filter builds a boolean Series and returns the rows where it is true, combining conditions with &, | and ~ rather than Python's and/or.",
            "Filtering before aggregation restricts a summary to the population the question names rather than the whole table.",
            "Writing df[df.a > 1 & df.b < 2] lets & bind before the comparisons and returns the wrong rows or an error.",
        ),
        (
            "Sorting",
            "Sorting reorders rows by one or more keys using stable algorithms, with na_position controlling where missing keys land.",
            "Sorting by time before a forward fill or a latest-record selection determines which observation counts as previous.",
            "Sorting a string date column orders dates lexicographically and misplaces differently formatted values.",
        ),
        (
            "Missing data",
            "pandas represents missing numeric values as NaN and missing nullable types as NA, and it treats None as missing in object columns.",
            "Counting missingness per column before deciding to drop or impute distinguishes a harmless gap from a systematically absent field.",
            "Calling dropna() with default arguments removes every row with any missing field and can discard most of a sparse table.",
        ),
        (
            "Groupby",
            "GroupBy splits rows by key, applies an aggregation or transformation within each group, and combines the results.",
            "Grouping by customer before computing totals turns transaction rows into one row per customer for a cohort analysis.",
            "Forgetting that groupby drops NaN keys by default hides the group whose key failed to parse.",
        ),
        (
            "Merge and join",
            "merge combines two DataFrames on shared keys using inner, left, right or outer joins, while join uses the index by default.",
            "A left join from the fact table preserves every transaction while attaching customer attributes where they exist.",
            "Joining on non-unique keys multiplies rows and inflates totals without raising an error.",
        ),
        (
            "Datetime basics",
            "A datetime column holds timestamps with optional timezone awareness, and the .dt accessor exposes components such as year, month and weekday.",
            "Converting strings with pd.to_datetime(..., errors='coerce') exposes unparseable dates as NaT so they can be investigated separately.",
            "Comparing timezone-aware and naive timestamps raises an error in pandas, and silently dropping the zone can shift events by hours.",
        ),
        (
            "String methods",
            "The .str accessor applies vectorised string operations such as contains, replace and extract to every element of a column.",
            "Normalising case, whitespace and punctuation before matching categories prevents duplicate groups such as 'North' and 'north '.",
            "Calling a Python string method directly on a Series instead of through .str raises an error or applies the method to the whole object.",
        ),
        (
            "Apply vs vectorisation",
            "apply calls a Python function per row or per value, while vectorised operations run the equivalent logic in compiled pandas or NumPy code.",
            "Vectorised arithmetic and .str or .dt methods are far faster than apply on large tables, so apply belongs where no built-in operation exists.",
            "Using apply with axis=1 for simple arithmetic hides a row loop and can be hundreds of times slower than a column operation.",
        ),
        (
            "A complete cleaning workflow",
            "A cleaning workflow sequences loading, profiling, type fixing, text and date normalisation, missing-value handling and validation into one reproducible script.",
            "Running the workflow from raw file to validated output means next month's extract receives the same decisions instead of ad hoc fixes.",
            "Cleaning interactively in a notebook without saving the sequence leaves no way to apply the same fixes to new data.",
        ),
    ],
    "references": [
        {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
        {"title": "10 minutes to pandas", "url": "https://pandas.pydata.org/docs/user_guide/10min.html"},
        {"title": "Python Data Science Handbook: pandas", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/03.00-introduction-to-pandas.html"},
        {"title": "pandas comparison with SQL", "url": "https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html"},
    ],
    "capstone": None,
    "notebook_title": "Working with pandas",
}

"""Course 10: Data Cleaning.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 10,
    "id": "data-cleaning",
    "title": "Data Cleaning",
    "level": "Fundamental",
    "track": "Data engineering",
    "description": (
        "Cleaning consumes more time than any other analytical stage and is where silent "
        "errors enter a result. This course treats cleaning as a documented, testable "
        "sequence: profile, define the entity, repair types and categories, handle missing "
        "values and validate the output."
    ),
    "prerequisites": [
        "pandas Fundamentals or equivalent.",
        "Data Collection or practical experience acquiring a dataset.",
    ],
    "prerequisite_courses": ["pandas-fundamentals", "data-collection"],
    "outcomes": [
        "Profile a dataset and identify type, range and completeness problems",
        "Distinguish missingness mechanisms and choose a defensible response",
        "Resolve duplicates, inconsistent categories and time-zone ambiguities",
        "Document and validate a cleaning recipe that others can rerun",
    ],
    "lesson_topics": [
        (
            "Profiling before cleaning",
            "Profiling summarises a dataset's shape, types, ranges, distinct values and missingness before any transformation.",
            "A profile reveals implausible values such as a negative age or a future date that cleaning should address first.",
            "Cleaning columns one at a time before seeing the whole table misses cross-column contradictions such as a discharge date before admission.",
        ),
        (
            "Missingness mechanisms",
            "Missing data are MCAR, MAR or MNAR depending on whether missingness relates to observed values, unobserved values or neither.",
            "Checking whether missing income differs by age group separates a random gap from a mechanism that can bias estimates.",
            "Dropping every incomplete row under MNAR can bias the remaining sample toward the values that are easier to observe.",
        ),
        (
            "Duplicate records",
            "Duplicate records are rows that refer to the same real entity, which may be exact copies or near-matches differing in spelling or spacing.",
            "Fuzzy matching on normalised names and dates identifies duplicates that an exact row comparison misses.",
            "Calling drop_duplicates() without defining the entity and key keeps whichever copy appears first, even when it is the stale one.",
        ),
        (
            "Type conversion",
            "Type conversion parses stored text into the type the values represent, such as integer, float, date or category.",
            "Converting a currency column by stripping symbols and commas before casting prevents text comparisons that sort '10' before '9'.",
            "Using astype(float) on a column with stray text raises an error, and coercing every bad value to missing hides where the corruption came from.",
        ),
        (
            "Text normalisation",
            "Text normalisation applies consistent case, whitespace, punctuation and encoding rules so that equivalent strings compare equal.",
            "Trimmed and case-folded country names collapse variants such as 'usa', 'USA' and 'United States' into one category.",
            "Stripping all punctuation from identifiers merges distinct codes and destroys information that was meaningful.",
        ),
        (
            "Outliers",
            "An outlier is a value far from the rest of its variable, which may be a data error, a different population or a genuine extreme event.",
            "Comparing an extreme value against its source record and its other columns decides whether to correct, flag or retain it.",
            "Removing every value beyond three standard deviations from a skewed distribution deletes legitimate tail observations.",
        ),
        (
            "Inconsistent categories",
            "Inconsistent categories arise when the same concept is encoded differently through free text, mixed capitalisation or merged labels.",
            "A value-count table with normalisation and a mapping table turns dozens of raw labels into a documented set of categories.",
            "Mapping unknown labels to 'other' without recording them hides new categories that may signal a change in the source system.",
        ),
        (
            "Dates and time zones",
            "Date cleaning parses formats, resolves ambiguous day-month orders and stores timestamps with an explicit time zone.",
            "Converting local timestamps to UTC before comparing events across regions prevents ordering errors around daylight-saving changes.",
            "Assuming every timestamp is in local time misplaces events by hours when a source switches to UTC.",
        ),
        (
            "Documenting a cleaning recipe",
            "A cleaning recipe is an ordered, executable record of each transformation, its reason and the rows it affected.",
            "Recording the recipe lets a reviewer reverse a decision and lets next month's data receive the same treatment.",
            "A narrative description that omits thresholds and order cannot be reproduced even by its author.",
        ),
        (
            "Validating the cleaned data",
            "Validation checks the cleaned data against explicit constraints such as types, ranges, uniqueness and referential consistency.",
            "Automated assertions run after every rebuild catch a broken join or a new bad category before it reaches a report.",
            "Validating only summary statistics misses row-level failures that cancel out in the aggregate.",
        ),
    ],
    "references": [
        {"title": "pandas: working with missing data", "url": "https://pandas.pydata.org/docs/user_guide/missing_data.html"},
        {"title": "OpenRefine documentation", "url": "https://openrefine.org/docs"},
        {"title": "IANA time zone database", "url": "https://www.iana.org/time-zones"},
        {"title": "W3C Data on the Web Best Practices", "url": "https://www.w3.org/TR/dwbp/"},
    ],
    "capstone": None,
    "notebook_title": "A cleaning recipe",
}

"""Course 13: Advanced Python for Data Analysis.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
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
}

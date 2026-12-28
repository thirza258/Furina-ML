"""Course 5: Python Programming for Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 5,
    "id": "python-for-data-science",
    "title": "Python Programming for Data Science",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "A practical first programming course. You will write functions, control flow, loops, small classes "
        "and error handling, and learn to structure an analysis script so it can be rerun and read by someone else."
    ),
    "prerequisites": ["None; no prior programming required."],
    "prerequisite_courses": [],
    "outcomes": [
        "Write and call functions with clear inputs and outputs",
        "Use lists, dictionaries, loops and comprehensions appropriately",
        "Read and write files and handle common errors",
        "Structure a small analysis as reusable modules rather than one long cell",
    ],
    "lesson_topics": [
        ("Variables and types", "A variable binds a name to an object, and the object's type determines which operations are valid.", "Checking type and value at the boundary of a dataset catches silent string-versus-number errors early.", "Relying on implicit coercion hides bugs such as concatenating text and numbers.",),
        ("Strings and formatting", "Strings are immutable sequences of characters with methods for searching, splitting and formatting.", "Cleaning column names and parsing labels are string operations that often determine whether a join succeeds.", "String comparison is case- and whitespace-sensitive unless explicitly normalised.",),
        ("Lists, tuples and dictionaries", "Lists hold ordered mutable sequences, tuples hold fixed sequences and dictionaries map keys to values.", "A dictionary is the natural structure for column metadata or parameter settings.", "Mutating a list while iterating over it skips elements in hard-to-see ways.",),
        ("Conditionals", "Conditional statements choose a branch based on a boolean expression.", "Guard clauses make data validation explicit before the main analysis runs.", "Comparing floats for exact equality fails because of binary representation.",),
        ("Loops and iteration", "Loops repeat an operation over a sequence, and iteration protocols let any object define what it yields.", "Row-wise loops are sometimes necessary but are often slower and clearer as vectorised operations.", "Appending to a DataFrame inside a loop is quadratic and becomes unusable on real data.",),
        ("Functions and arguments", "A function packages a reusable computation with named inputs, a return value and a local scope.", "Small pure functions are easier to test and reuse across notebooks.", "Functions that mutate their arguments surprise callers and make results order-dependent.",),
        ("Comprehensions and generators", "A comprehension builds a collection from an iterable, and a generator yields values lazily.", "Generators keep memory bounded when processing a large file line by line.", "A generator can be consumed only once, so reusing it silently produces empty results.",),
        ("Errors and exceptions", "Exceptions signal that an operation could not be completed, and handlers decide whether to recover or fail.", "Catching a specific exception with a useful message turns a silent data problem into a visible one.", "A bare except swallows programming errors and makes debugging nearly impossible.",),
        ("Modules and imports", "A module is a file of definitions that other code can import, with a namespace that prevents name collisions.", "Moving repeated notebook code into a module makes it testable and versionable.", "Importing a module for its side effects makes behaviour depend on import order.",),
        ("Classes and objects", "A class bundles data with the operations that act on it, and an instance holds one object's state.", "A small class can represent a dataset version or an analysis configuration with validation.", "Inheritance used for code reuse without a real is-a relationship creates fragile hierarchies.",),
        ("Reading and writing files", "File handling opens a resource, reads or writes content and closes it deterministically.", "A with-block guarantees closure even when an exception occurs.", "Assuming a file is UTF-8 without checking causes silent corruption on legacy exports.",),
        ("Testing and debugging", "A test asserts a property of code on a known input, and debugging narrows a failure to its smallest cause.", "A few high-value tests on data preparation catch regressions before they reach a report.", "Testing only the happy path leaves error handling unverified.",),
    ],
    "references": [
        {"title": "The Python Tutorial", "url": "https://docs.python.org/3/tutorial/"},
        {"title": "Python Data Science Handbook (free online)", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/"},
        {"title": "pytest documentation", "url": "https://docs.pytest.org/en/stable/"},
    ],
    "capstone": {
        "title": "A reusable data-cleaning script",
        "brief": "Write a Python script that loads a CSV, validates its schema, cleans it with documented steps and writes a new file. Include tests for the validation and cleaning functions.",
        "deliverables": [
            "A module with functions and a command-line entry point",
            "Tests covering valid and invalid input",
            "A short README describing the usage and assumptions",
        ],
        "rubric": [
            "Functions have clear responsibilities",
            "Errors are reported, not swallowed",
            "Tests cover the failure paths",
            "The script can be rerun on the same input",
        ],
    },
    "notebook_title": "Python for data analysis",
}

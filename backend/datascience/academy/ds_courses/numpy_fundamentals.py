"""Course 6: NumPy Fundamentals.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 6,
    "id": "numpy-fundamentals",
    "title": "NumPy Fundamentals",
    "level": "Fundamental",
    "track": "Programming",
    "description": (
        "NumPy is the array engine beneath pandas and scikit-learn. This course covers array creation, "
        "indexing, broadcasting, vectorisation and the numerical habits that prevent silent errors."
    ),
    "prerequisites": ["Python Programming for Data Science or equivalent."],
    "prerequisite_courses": ["python-for-data-science"],
    "outcomes": [
        "Create, reshape and slice arrays without copying by accident",
        "Explain broadcasting rules and use them deliberately",
        "Replace slow loops with vectorised operations",
        "Recognise floating-point and missing-value pitfalls",
    ],
    "lesson_topics": [
        ("Arrays and dtypes", "A NumPy array is a fixed-type, contiguous block of values with a shape and strides.", "Choosing a dtype controls memory and precision, and an integer array silently truncates decimals.", "Reading a numeric column as an integer array after division loses the fractional part.",),
        ("Shape and reshape", "Shape describes the length of each dimension, and reshape reinterprets the same data with a new shape.", "Keeping a matrix as (rows, features) is what libraries expect, and a stray (features,) vector breaks many operations.", "Reshaping without checking the total size raises an error or, worse, silently reorders data when using flatten.",),
        ("Indexing and slicing", "Basic slicing returns a view, while advanced indexing returns a copy; modifying one affects the original.", "Assigning into a slice is an efficient way to update selected rows, while mutating a copy does nothing.", "Assuming fancy indexing returns a view leads to assignments that silently have no effect.",),
        ("Broadcasting", "Broadcasting stretches arrays with compatible trailing dimensions so operations can be expressed without explicit loops.", "Subtracting a column mean from every row is a broadcast and is both concise and fast.", "Broadcasting a (n,) vector against a (n, m) matrix may align along the wrong axis and produce a plausible but wrong result.",),
        ("Vectorisation", "Vectorisation expresses an operation over a whole array so the loop runs in compiled code.", "Replacing a Python loop over rows with array arithmetic can be orders of magnitude faster.", "Vectorising an operation that cannot be expressed elementwise can raise memory use dramatically.",),
        ("Aggregations and axes", "An aggregation reduces values along an axis, and the axis argument names the dimension that disappears.", "axis=0 aggregates across rows, producing one value per column, which is usually what a column summary needs.", "Using the wrong axis produces a result with the right type and the wrong meaning.",),
        ("Boolean masks", "A boolean mask selects elements where a condition is true and can be combined with logical operators.", "Filtering rows with df[df.revenue > 0] is a mask operation that preserves the row index.", "Using and/or instead of &/| on arrays evaluates truth values elementwise incorrectly.",),
        ("Random numbers, missing values and floating point", "A random number generator produces reproducible streams from a seed, NaN propagates through most arithmetic, and floating-point equality is rarely exact.", "Passing an explicit generator makes a simulation repeatable, while np.isnan and a tolerance such as np.allclose keep comparisons honest.", "Calling the global random state makes results depend on the order of unrelated code, and comparing a computed value to zero with == can fail because of accumulated rounding error.",),
    ],
    "references": [
        {"title": "NumPy absolute beginner tutorial", "url": "https://numpy.org/doc/stable/user/absolute_beginners.html"},
        {"title": "NumPy broadcasting rules", "url": "https://numpy.org/doc/stable/user/basics.broadcasting.html"},
        {"title": "Python Data Science Handbook: NumPy", "url": "https://jakevdp.github.io/PythonDataScienceHandbook/02.00-introduction-to-numpy.html"},
    ],
    "capstone": None,
    "notebook_title": "Arrays from the ground up",
}

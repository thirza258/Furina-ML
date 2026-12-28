"""Course specs 1-6: the first half of the fundamental level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    introduction_to_data_science,
    mathematics_for_data_science,
    numpy_fundamentals,
    probability_fundamentals,
    python_for_data_science,
    statistics_fundamentals,
)

SPECS = [
    introduction_to_data_science.SPEC,
    mathematics_for_data_science.SPEC,
    probability_fundamentals.SPEC,
    statistics_fundamentals.SPEC,
    python_for_data_science.SPEC,
    numpy_fundamentals.SPEC,
]

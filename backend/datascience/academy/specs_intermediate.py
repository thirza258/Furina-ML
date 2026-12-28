"""Course specs 13-24: the intermediate level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    advanced_pandas,
    advanced_python_for_data_analysis,
)

SPECS = [
    advanced_python_for_data_analysis.SPEC,
    advanced_pandas.SPEC,
]

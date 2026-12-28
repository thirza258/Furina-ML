"""Course specs 15-18: analytical SQL, inference and exploratory analysis.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    advanced_eda,
    advanced_sql,
    hypothesis_testing,
    statistical_inference,
)

SPECS = [
    advanced_sql.SPEC,
    statistical_inference.SPEC,
    hypothesis_testing.SPEC,
    advanced_eda.SPEC,
]

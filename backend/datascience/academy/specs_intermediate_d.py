"""Course specs 22-24: the final intermediate courses.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    experimental_design,
    time_series_analysis,
    web_scraping,
)

SPECS = [
    experimental_design.SPEC,
    time_series_analysis.SPEC,
    web_scraping.SPEC,
]

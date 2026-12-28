"""Course specs 7-12: tabular analysis, data acquisition, SQL, cleaning,
visualization and exploratory analysis.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    data_cleaning,
    data_collection,
    data_visualization_fundamentals,
    introduction_to_eda,
    pandas_fundamentals,
    sql_for_data_science,
)

SPECS = [
    pandas_fundamentals.SPEC,
    data_collection.SPEC,
    sql_for_data_science.SPEC,
    data_cleaning.SPEC,
    data_visualization_fundamentals.SPEC,
    introduction_to_eda.SPEC,
]

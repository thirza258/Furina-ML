"""Course specs 19-21: visualization storytelling, feature engineering and business analytics.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    business_analytics,
    data_visualization_storytelling,
    feature_engineering,
)

SPECS = [
    data_visualization_storytelling.SPEC,
    feature_engineering.SPEC,
    business_analytics.SPEC,
]

"""Course specs 25-36: the advanced level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    advanced_experimental_analysis,
    advanced_statistical_modeling,
    advanced_time_series,
    advanced_visualization,
    bayesian_statistics,
    causal_inference,
    data_mining_patterns,
    geospatial_data_science,
    multivariate_statistics,
    network_analytics,
    survival_analysis,
    text_analytics,
)

SPECS = [
    advanced_statistical_modeling.SPEC,
    bayesian_statistics.SPEC,
    multivariate_statistics.SPEC,
    causal_inference.SPEC,
    advanced_time_series.SPEC,
    survival_analysis.SPEC,
    geospatial_data_science.SPEC,
    text_analytics.SPEC,
    network_analytics.SPEC,
    advanced_visualization.SPEC,
    data_mining_patterns.SPEC,
    advanced_experimental_analysis.SPEC,
]

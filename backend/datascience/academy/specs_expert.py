"""Course specs 37-50: the expert level.

Each lesson tuple is ``(title, definition, application, common_mistake)``.
The builder turns those four sentences into the complete lesson. These courses
assume calculus, linear algebra and programming fluency, and several lessons
state the assumptions on which a claim depends.

Each course lives in its own module under ``ds_courses``; this module lists
them in catalogue order.
"""

from __future__ import annotations

from datascience.academy.ds_courses import (
    advanced_bayesian_computation,
    advanced_econometrics,
    advanced_optimization,
    causal_inference_advanced,
    data_engineering_for_scientists,
    distributed_data_processing,
    high_dimensional_statistics,
    nonparametric_statistics,
    prescriptive_analytics,
    probabilistic_graphical_models,
    research_methods,
    scientific_computing,
    statistical_learning_theory,
    streaming_data_science,
)

SPECS = [
    statistical_learning_theory.SPEC,
    advanced_bayesian_computation.SPEC,
    causal_inference_advanced.SPEC,
    nonparametric_statistics.SPEC,
    high_dimensional_statistics.SPEC,
    advanced_econometrics.SPEC,
    probabilistic_graphical_models.SPEC,
    advanced_optimization.SPEC,
    distributed_data_processing.SPEC,
    streaming_data_science.SPEC,
    data_engineering_for_scientists.SPEC,
    scientific_computing.SPEC,
    prescriptive_analytics.SPEC,
    research_methods.SPEC,
]

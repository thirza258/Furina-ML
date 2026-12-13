"""Facade for the statistical workbench.

Views import one module; each capability keeps its own implementation so the
statistical code stays testable and reviewable.
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from datascience.services.correlation import (
    CorrelationError,
    categorical_association,
    correlation_matrix,
    covariance_matrix,
    partial_correlation,
    point_biserial,
)
from datascience.services.descriptive import describe_dataframe
from datascience.services.distributions import (
    DistributionError,
    available_distributions,
    evaluate as evaluate_distribution,
)
from datascience.services.hypothesis import (
    StatisticsError,
    adjust_pvalues,
    assumptions_diagnostics,
    power_analysis,
    run_hypothesis_test,
    test_catalogue,
)

__all__ = [
    "CorrelationError",
    "DistributionError",
    "StatisticsError",
    "assumptions_diagnostics",
    "available_distributions",
    "categorical_association",
    "correlation_matrix",
    "covariance_matrix",
    "describe_dataframe",
    "evaluate_distribution",
    "partial_correlation",
    "point_biserial",
    "power_analysis",
    "run_hypothesis_test",
    "test_catalogue",
    "adjust_pvalues",
]
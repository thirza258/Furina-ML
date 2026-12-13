"""Correlation and association analysis.

Correlation is reported as a matrix, a list of pairwise estimates and a
plain-language caveat: association is not causation. Pairwise complete
observations are used, and every pair reports the n it actually saw so a
matrix entry is never mistaken for a full-sample result.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from core.ml.io import json_safe

METHODS = {"pearson", "spearman", "kendall"}


class CorrelationError(ValueError):
    """A user-correctable correlation request problem."""


def _numeric_frame(df: pd.DataFrame, columns: Iterable[str] | None) -> tuple[pd.DataFrame, list[str]]:
    if columns is None:
        candidates = [
            str(column)
            for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
        ]
    else:
        candidates = [str(column) for column in columns]
        missing = [column for column in candidates if column not in df.columns]
        if missing:
            raise CorrelationError(
                f"Column(s) not found: {', '.join(missing)}."
            )
    frame = pd.DataFrame(index=df.index)
    for column in candidates:
        frame[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # A column with no variance cannot correlate with anything.
    usable = [column for column in frame.columns if frame[column].notna().sum() >= 2 and frame[column].nunique(dropna=True) > 1]
    return frame[usable], usable


def _pair(a: pd.Series, b: pd.Series, method: str) -> tuple[float | None, float | None, int]:
    pair = pd.DataFrame({"a": a, "b": b}).dropna()
    n = len(pair)
    if n < 3:
        return None, None, n
    if pair["a"].nunique() <= 1 or pair["b"].nunique() <= 1:
        return None, None, n
    try:
        if method == "pearson":
            result = stats.pearsonr(pair["a"], pair["b"])
        elif method == "spearman":
            result = stats.spearmanr(pair["a"], pair["b"])
        else:
            result = stats.kendalltau(pair["a"], pair["b"])
        return float(result.statistic), float(result.pvalue), n
    except (ValueError, FloatingPointError):
        return None, None, n


def correlation_matrix(
    df: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    method: str = "pearson",
    alpha: float = 0.05,
    correction: str | None = "holm",
) -> dict:
    """Compute a correlation matrix with pairwise p-values and adjustments."""
    method = str(method or "pearson").lower()
    if method not in METHODS:
        raise CorrelationError("method must be pearson, spearman or kendall.")
    if not 0 < float(alpha) < 1:
        raise CorrelationError("alpha must lie between 0 and 1.")
    frame, names = _numeric_frame(df, columns)
    if len(names) < 2:
        raise CorrelationError("At least two numeric columns with variation are needed.")
    matrix: list[list[float | None]] = [[None] * len(names) for _ in names]
    p_matrix: list[list[float | None]] = [[None] * len(names) for _ in names]
    n_matrix: list[list[int | None]] = [[None] * len(names) for _ in names]
    pairs: list[dict] = []
    for i, first in enumerate(names):
        matrix[i][i] = 1.0
        p_matrix[i][i] = 0.0
        n_matrix[i][i] = int(frame[first].notna().sum())
        for j in range(i + 1, len(names)):
            second = names[j]
            coefficient, p_value, n = _pair(frame[first], frame[second], method)
            matrix[i][j] = matrix[j][i] = coefficient
            p_matrix[i][j] = p_matrix[j][i] = p_value
            n_matrix[i][j] = n_matrix[j][i] = n
            pairs.append(
                {
                    "x": first,
                    "y": second,
                    "coefficient": coefficient,
                    "p_value": p_value,
                    "n": n,
                }
            )
    valid = [pair for pair in pairs if pair["p_value"] is not None]
    if correction and valid:
        from datascience.services.hypothesis import adjust_pvalues

        adjusted = adjust_pvalues([pair["p_value"] for pair in valid], correction)
        for pair, entry in zip(valid, adjusted):
            pair["adjusted_p_value"] = entry["adjusted"]
    for pair in pairs:
        pair.setdefault("adjusted_p_value", None)

    pairs.sort(key=lambda pair: abs(pair["coefficient"]) if pair["coefficient"] is not None else -1, reverse=True)
    strongest = pairs[0] if pairs else None
    return json_safe(
        {
            "method": method,
            "columns": names,
            "matrix": matrix,
            "p_values": p_matrix,
            "n": n_matrix,
            "pairs": pairs,
            "correction": correction,
            "alpha": float(alpha),
            "strongest": strongest,
            "caveats": [
                "Correlation measures linear (Pearson) or monotonic (Spearman/Kendall) association, not causation.",
                "A correlation can be produced by a third variable, by selection, or by the way the data were collected.",
                "Pairwise complete observations can differ between cells; read the n matrix before comparing coefficients.",
            ],
        }
    )


def covariance_matrix(df: pd.DataFrame, columns: Iterable[str] | None = None) -> dict:
    frame, names = _numeric_frame(df, columns)
    if len(names) < 1:
        raise CorrelationError("At least one numeric column with variation is needed.")
    covariance = frame[names].cov()
    return json_safe(
        {
            "columns": names,
            "matrix": covariance.to_numpy().tolist(),
            "notes": ["Covariance is scale-dependent; a correlation matrix is easier to compare across variables."],
        }
    )


def partial_correlation(
    df: pd.DataFrame, *, x: str, y: str, controls: Iterable[str], method: str = "pearson"
) -> dict:
    """Correlation between x and y after residualising both on controls."""
    controls = [str(column) for column in controls]
    if not controls:
        return {"x": x, "y": y, "controls": [], **correlation_matrix(df, columns=[x, y], method=method)}
    if method != "pearson":
        raise CorrelationError("Partial correlation is implemented for Pearson correlation.")
    frame = pd.DataFrame(
        {column: pd.to_numeric(df[column], errors="coerce") for column in [x, y, *controls]}
    ).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(frame)
    if n < len(controls) + 3:
        raise CorrelationError("Too few complete rows for the requested number of controls.")
    design = np.column_stack([np.ones(n), frame[controls].to_numpy(dtype="float64")])
    residuals = {}
    for column in (x, y):
        coefficients, *_ = np.linalg.lstsq(design, frame[column].to_numpy(dtype="float64"), rcond=None)
        residuals[column] = frame[column].to_numpy(dtype="float64") - design @ coefficients
    coefficient, p_value, _ = _pair(pd.Series(residuals[x]), pd.Series(residuals[y]), "pearson")
    return json_safe(
        {
            "x": x,
            "y": y,
            "controls": controls,
            "method": "pearson",
            "coefficient": coefficient,
            "p_value": p_value,
            "n": n,
            "df": n - len(controls) - 2,
            "notes": [
                "Partial correlation removes the linear association with the control variables; it does not establish causation.",
                "A control variable that is a consequence of x or y can introduce collider bias.",
            ],
        }
    )


def categorical_association(df: pd.DataFrame, *, column_a: str, column_b: str) -> dict:
    from datascience.services.hypothesis import chi_square

    return chi_square(df, {"column_a": column_a, "column_b": column_b, "alpha": 0.05})


def point_biserial(df: pd.DataFrame, numeric_column: str, binary_column: str) -> dict:
    """Correlation between a numeric outcome and a two-level variable."""
    binary = df[binary_column]
    values = binary.dropna().unique()
    if len(values) != 2:
        raise CorrelationError("The grouping column must have exactly two non-missing values.")
    mapping = {str(value): index for index, value in enumerate(sorted(values, key=str))}
    coded = binary.map(lambda value: mapping.get(str(value)) if pd.notna(value) else np.nan)
    return json_safe(
        correlation_matrix(
            pd.DataFrame({numeric_column: df[numeric_column], binary_column: coded}),
            columns=[numeric_column, binary_column],
            method="pearson",
        )
    )
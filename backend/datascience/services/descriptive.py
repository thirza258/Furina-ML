"""Descriptive statistics for numeric, categorical and datetime columns.

The output is deliberately explicit: every statistic is named and every
missing value is visible in ``count`` versus ``missing``. No value is
substituted when it cannot be computed.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.ml.io import json_safe
from core.ml.profiling import column_kind

DEFAULT_PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _selected_columns(df: pd.DataFrame, columns: Iterable[str] | None) -> list[str]:
    if columns is None:
        return [str(column) for column in df.columns]
    requested = [str(column) for column in columns]
    missing = [column for column in requested if column not in df.columns]
    if missing:
        raise ValueError(
            f"Column(s) not found: {', '.join(missing)}. "
            f"Available: {', '.join(str(column) for column in df.columns)}."
        )
    # Preserve the order the caller asked for, without duplicates.
    return list(dict.fromkeys(requested))


def _mode(values: pd.Series) -> tuple[Any, int, list[Any]]:
    counts = values.value_counts(dropna=True)
    if counts.empty:
        return None, 0, []
    top = counts.iloc[0]
    modes = [str(value) for value, count in counts.items() if count == top][:10]
    return json_safe(counts.index[0]), int(top), modes


def _numeric(series: pd.Series, percentiles: Iterable[float]) -> dict:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    non_null = values.dropna()
    count = int(non_null.size)
    missing = int(series.isna().sum() + (values.isna() & ~series.isna()).sum())
    result: dict[str, Any] = {
        "column": str(series.name),
        "kind": "numeric",
        "count": count,
        "missing": missing,
        "mean": None,
        "median": None,
        "mode": None,
        "mode_count": 0,
        "variance": None,
        "std": None,
        "range": None,
        "min": None,
        "max": None,
        "q1": None,
        "q3": None,
        "iqr": None,
        "skewness": None,
        "kurtosis": None,
        "sum": None,
        "cv": None,
        "zeros": 0,
        "negative": 0,
        "percentiles": {},
    }
    if count == 0:
        return json_safe(result)

    mode_value, mode_count, _modes = _mode(non_null)
    q1, median, q3 = (float(non_null.quantile(part)) for part in (0.25, 0.5, 0.75))
    mean = float(non_null.mean())
    std = float(non_null.std(ddof=1)) if count > 1 else None
    result.update(
        {
            "mean": mean,
            "median": median,
            "mode": mode_value,
            "mode_count": mode_count,
            "variance": float(non_null.var(ddof=1)) if count > 1 else None,
            "std": std,
            "range": float(non_null.max() - non_null.min()),
            "min": float(non_null.min()),
            "max": float(non_null.max()),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "skewness": _finite(non_null.skew()) if count > 2 else None,
            "kurtosis": _finite(non_null.kurtosis()) if count > 3 else None,
            "sum": float(non_null.sum()),
            "cv": std / mean if std is not None and mean not in (0, -0.0) else None,
            "zeros": int((non_null == 0).sum()),
            "negative": int((non_null < 0).sum()),
            "percentiles": {
                str(float(part)): float(non_null.quantile(part / 100))
                for part in percentiles
            },
        }
    )
    return json_safe(result)


def _categorical(series: pd.Series) -> dict:
    non_null = series.dropna()
    mode_value, mode_count, modes = _mode(non_null)
    counts = non_null.astype(str).value_counts()
    total = int(counts.sum())
    shares = counts / total if total else counts
    return json_safe(
        {
            "column": str(series.name),
            "kind": column_kind(series),
            "count": int(non_null.size),
            "missing": int(series.isna().sum()),
            "unique": int(non_null.nunique()),
            "mode": mode_value,
            "mode_count": mode_count,
            "modes": modes,
            "top_values": [
                {"value": str(value)[:120], "count": int(count)}
                for value, count in counts.head(20).items()
            ],
            "top_share": float(shares.iloc[0]) if len(shares) else None,
            "entropy": float(-(shares * np.log2(shares)).sum()) if len(shares) else None,
        }
    )


def _datetime(series: pd.Series) -> dict:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    valid = parsed.dropna()
    return json_safe(
        {
            "column": str(series.name),
            "kind": "datetime",
            "count": int(valid.size),
            "missing": int(series.isna().sum() + (parsed.isna() & ~series.isna()).sum()),
            "min": valid.min() if len(valid) else None,
            "max": valid.max() if len(valid) else None,
            "range_days": float((valid.max() - valid.min()).total_seconds() / 86400) if len(valid) else None,
            "unique": int(valid.nunique()),
        }
    )


def describe_dataframe(
    df: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
) -> dict:
    """Compute descriptive statistics for the selected columns."""
    selected = _selected_columns(df, columns)
    numeric: list[dict] = []
    categorical: list[dict] = []
    datetime: list[dict] = []
    for name in selected:
        series = df[name]
        kind = column_kind(series)
        if kind == "numeric":
            numeric.append(_numeric(series, percentiles))
        elif kind == "datetime":
            datetime.append(_datetime(series))
        else:
            categorical.append(_categorical(series))
    return {
        "overview": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "selected_columns": len(selected),
            "numeric_columns": len(numeric),
            "categorical_columns": len(categorical),
            "datetime_columns": len(datetime),
            "missing_cells": int(df[selected].isna().sum().sum()) if selected else 0,
        },
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime,
        "notes": [
            "Variance and standard deviation use the sample (n-1) denominator.",
            "Skewness and kurtosis are the bias-corrected sample estimates reported by pandas.",
            "A mean above the median suggests a right-skewed distribution; inspect the histogram before relying on the mean.",
        ],
    }
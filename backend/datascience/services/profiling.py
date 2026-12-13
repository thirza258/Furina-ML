"""Dataset profiling and data-quality diagnostics.

``core.ml.profiling`` already classifies columns for the ML workbench. This
module builds on it rather than repeating that logic, then adds what an analyst
needs before trusting a table: quantiles, dispersion and shape, zero counts,
identifier and date detection, placeholder codes, high-cardinality flags,
outlier counts and a prioritised quality report.

Everything returned here is JSON-safe. The profile is computed from at most
``PROFILE_ROWS`` rows and the result says how many rows it saw, so a large file
is never silently treated as if every row had been inspected.
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from core.ml.io import json_safe
from core.ml.profiling import profile_dataframe

#: Rows used for profiling. Large datasets are sampled deterministically.
PROFILE_ROWS = 100_000
#: A value appearing at least this often is treated as a placeholder code.
PLACEHOLDER_TOKENS = {
    "?",
    "??",
    "na",
    "n/a",
    "null",
    "none",
    "nil",
    "unknown",
    "missing",
    "-",
    "--",
    ".",
    "#n/a",
    "not available",
    "not given",
    "999",
    "-1",
}
_IDENTIFIER_HINTS = re.compile(r"(^|_)(id|uuid|guid|key|code|number|no)$", re.IGNORECASE)
_DATE_HINT = re.compile(r"(date|time|timestamp|created|updated|month|year|day)", re.IGNORECASE)


def _json(value: Any) -> Any:
    return json_safe(value)


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sample(df: pd.DataFrame, limit: int = PROFILE_ROWS) -> tuple[pd.DataFrame, bool]:
    if len(df) <= limit:
        return df, False
    # ``random_state`` makes the profile reproducible for the same bytes.
    return df.sample(n=limit, random_state=0), True


def _numeric_series(series: pd.Series) -> pd.Series:
    try:
        values = pd.to_numeric(series, errors="coerce")
    except (TypeError, ValueError):
        return pd.Series(dtype="float64")
    return values.replace([np.inf, -np.inf], np.nan)


def _numeric_details(series: pd.Series) -> dict:
    values = _numeric_series(series).dropna()
    if values.empty:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "max": None,
            "iqr": None,
            "skewness": None,
            "kurtosis": None,
            "zeros": 0,
            "outliers_iqr": 0,
            "outlier_pct": 0.0,
            "cv": None,
        }
    q1, median, q3 = (float(values.quantile(part)) for part in (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int(((values < lower) | (values > upper)).sum())
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else None
    return {
        "count": int(values.size),
        "mean": mean,
        "std": std,
        "min": float(values.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(values.max()),
        "iqr": iqr,
        "skewness": _float(values.skew()) if len(values) > 2 else None,
        "kurtosis": _float(values.kurtosis()) if len(values) > 3 else None,
        "zeros": int((values == 0).sum()),
        "outliers_iqr": outliers,
        "outlier_pct": round(outliers / len(values) * 100, 2),
        "cv": _float(std / mean) if std is not None and mean not in (0, -0.0) else None,
    }


def _categorical_details(series: pd.Series) -> dict:
    non_null = series.dropna()
    if non_null.empty:
        return {"count": 0, "unique": 0, "top_values": [], "top_share": None, "entropy": None}
    try:
        counts = non_null.astype(str).value_counts()
    except (TypeError, ValueError):
        counts = non_null.value_counts()
    total = int(counts.sum())
    shares = counts / total
    entropy = float(-(shares * np.log2(shares)).sum()) if len(shares) > 1 else 0.0
    return {
        "count": total,
        "unique": int(counts.size),
        "top_values": [
            {"value": str(value)[:120], "count": int(count)}
            for value, count in counts.head(10).items()
        ],
        "top_share": round(float(shares.iloc[0]), 4),
        "entropy": round(entropy, 4),
    }


def _date_ratio(series: pd.Series) -> tuple[float, int]:
    """How much of a column parses as a date, and how many distinct dates."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0.0, 0
    sample = non_null.head(500).astype(str)
    # Pure integers are IDs or counts, not dates, even though pandas will parse
    # some of them as epoch numbers.
    if sample.str.fullmatch(r"[+-]?\d+(\.\d+)?").mean() > 0.95:
        return 0.0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            try:
                parsed = pd.to_datetime(sample, errors="coerce")
            except (TypeError, ValueError):
                return 0.0, 0
    success = float(parsed.notna().mean())
    return success, int(parsed.dropna().nunique())


def _looks_like_identifier(column: dict, series: pd.Series, n_rows: int) -> bool:
    if n_rows == 0:
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    unique = int(non_null.nunique())
    if unique <= 1:
        return False
    name = str(column.get("name") or "")
    hinted = bool(_IDENTIFIER_HINTS.search(name))
    all_unique = unique == len(non_null)
    if hinted and unique / max(1, len(non_null)) >= 0.9:
        return True
    if all_unique and unique >= max(10, int(0.5 * n_rows)):
        return True
    return False


def _placeholder_count(series: pd.Series) -> int:
    try:
        values = series.dropna().astype(str).str.strip().str.lower()
    except (TypeError, ValueError):
        return 0
    return int(values.isin(PLACEHOLDER_TOKENS).sum())


def _whitespace_count(series: pd.Series) -> int:
    if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
        return 0
    try:
        values = series.dropna().astype(str)
    except (TypeError, ValueError):
        return 0
    return int((values != values.str.strip()).sum())


def _enhance_column(column: dict, series: pd.Series, n_rows: int) -> dict:
    """Add analyst-facing statistics to one ``core.ml`` column profile."""
    enhanced = dict(column)
    non_null = series.dropna()
    enhanced["non_null"] = int(len(non_null))
    enhanced["missing_pct"] = column.get("missing_pct", 0.0)
    try:
        enhanced["memory_bytes"] = int(series.memory_usage(deep=True))
    except (TypeError, ValueError):
        enhanced["memory_bytes"] = 0
    enhanced["distinct_ratio"] = round(
        int(column.get("unique") or 0) / max(1, len(non_null)), 4
    )
    enhanced["is_constant"] = bool(len(non_null) > 0 and int(column.get("unique") or 0) <= 1)
    enhanced["possible_identifier"] = _looks_like_identifier(column, series, n_rows)
    enhanced["placeholder_count"] = _placeholder_count(series)
    enhanced["whitespace_issues"] = _whitespace_count(series)
    enhanced["high_cardinality"] = bool(
        column.get("kind") in {"categorical", "text"}
        and int(column.get("unique") or 0) > max(50, int(0.5 * max(1, len(non_null))))
    )
    enhanced["numeric_details"] = (
        _numeric_details(series) if column.get("kind") == "numeric" else None
    )
    enhanced["categorical_details"] = (
        _categorical_details(series)
        if column.get("kind") in {"categorical", "boolean", "text"}
        else None
    )
    date_ratio, date_unique = _date_ratio(series) if column.get("kind") in {"categorical", "text"} else (0.0, 0)
    enhanced["date_parse_ratio"] = round(date_ratio, 3)
    enhanced["looks_like_date"] = bool(date_ratio >= 0.9 and date_unique >= 3)
    enhanced["name_suggests_date"] = bool(_DATE_HINT.search(str(column.get("name") or "")))

    # Mixed-type detection: text that is mostly, but not entirely, numeric.
    if column.get("kind") in {"categorical", "text"} and len(non_null) > 0:
        numeric_ratio = float(_numeric_series(non_null).notna().mean())
        enhanced["numeric_parse_ratio"] = round(numeric_ratio, 3)
        enhanced["mixed_type"] = bool(0.5 <= numeric_ratio < 0.999)
    else:
        enhanced["numeric_parse_ratio"] = None
        enhanced["mixed_type"] = False
    return _json(enhanced)


def quality_warnings(df: pd.DataFrame, columns: list[dict]) -> list[dict]:
    """Prioritised, human-readable data-quality findings.

    Each warning names a code, a severity, the column it concerns and a
    concrete next step. Only observations are made; nothing is called an
    error merely because it is unusual.
    """
    warnings: list[dict] = []
    n_rows = int(len(df))
    if n_rows == 0:
        warnings.append(
            {
                "code": "empty_dataset",
                "severity": "critical",
                "column": None,
                "message": "The dataset has no rows. Nothing can be analysed until data is imported.",
            }
        )
        return warnings

    try:
        duplicate_rows = int(df.duplicated().sum())
    except (TypeError, ValueError):
        duplicate_rows = 0
    if duplicate_rows:
        warnings.append(
            {
                "code": "duplicate_rows",
                "severity": "warning" if duplicate_rows < n_rows else "critical",
                "column": None,
                "message": (
                    f"{duplicate_rows:,} of {n_rows:,} rows are exact duplicates "
                    f"({duplicate_rows / n_rows * 100:.1f}%). Check whether they are "
                    "genuine repeats or an import artefact before removing them."
                ),
            }
        )

    for column in columns:
        name = str(column.get("name") or "")
        missing = int(column.get("missing") or 0)
        pct = float(column.get("missing_pct") or 0)
        if missing:
            warnings.append(
                {
                    "code": "missing_values",
                    "severity": "critical" if pct >= 50 else "warning",
                    "column": name,
                    "message": (
                        f"{name}: {missing:,} values are missing ({pct:.1f}%). "
                        + (
                            "More than half the column is absent; it may not support a reliable analysis."
                            if pct >= 50
                            else "Check whether the gaps are random or carry meaning."
                        )
                    ),
                }
            )
        if column.get("is_constant"):
            warnings.append(
                {
                    "code": "constant_column",
                    "severity": "info",
                    "column": name,
                    "message": f"{name}: only one distinct value. It cannot explain variation in another column.",
                }
            )
        if column.get("possible_identifier"):
            warnings.append(
                {
                    "code": "possible_identifier",
                    "severity": "info",
                    "column": name,
                    "message": (
                        f"{name}: nearly every row has a different value. This is probably an "
                        "identifier; exclude it from modelling and from correlation analysis."
                    ),
                }
            )
        if column.get("placeholder_count"):
            warnings.append(
                {
                    "code": "placeholder_values",
                    "severity": "warning",
                    "column": name,
                    "message": (
                        f"{name}: {int(column['placeholder_count']):,} values look like "
                        "missing-value codes ('?', 'unknown', -1, 999, ...). Treat them "
                        "explicitly; they are not empty cells."
                    ),
                }
            )
        if column.get("whitespace_issues"):
            warnings.append(
                {
                    "code": "whitespace",
                    "severity": "info",
                    "column": name,
                    "message": (
                        f"{name}: {int(column['whitespace_issues']):,} text values have leading "
                        "or trailing whitespace, which splits categories. Trim them."
                    ),
                }
            )
        if column.get("high_cardinality") and column.get("kind") != "text":
            warnings.append(
                {
                    "code": "high_cardinality",
                    "severity": "warning",
                    "column": name,
                    "message": (
                        f"{name}: {int(column.get('unique') or 0):,} distinct values. "
                        "Grouping, charts and one-hot encodings may be unstable; consider "
                        "grouping rare levels."
                    ),
                }
            )
        if column.get("mixed_type"):
            warnings.append(
                {
                    "code": "mixed_types",
                    "severity": "warning",
                    "column": name,
                    "message": (
                        f"{name}: {float(column.get('numeric_parse_ratio') or 0) * 100:.0f}% of "
                        "values parse as numbers. The column was read as text; inspect the "
                        "remaining values, then cast it to a numeric type."
                    ),
                }
            )
        numeric = column.get("numeric_details") or {}
        if numeric and numeric.get("outlier_pct", 0) >= 5:
            warnings.append(
                {
                    "code": "many_outliers",
                    "severity": "info",
                    "column": name,
                    "message": (
                        f"{name}: {numeric['outliers_iqr']:,} values "
                        f"({numeric['outlier_pct']:.1f}%) fall outside 1.5 x IQR. "
                        "That can be a skewed but valid distribution, not automatically an error."
                    ),
                }
            )
        if column.get("looks_like_date"):
            warnings.append(
                {
                    "code": "date_stored_as_text",
                    "severity": "info",
                    "column": name,
                    "message": (
                        f"{name}: values parse as dates but were imported as text. Convert the "
                        "column to a datetime type before time-series analysis."
                    ),
                }
            )
    return warnings


def _recommendations(columns: list[dict], warnings: list[dict]) -> list[dict]:
    """Follow-up investigations, phrased as suggestions rather than results."""
    suggestions: list[dict] = []
    names = [str(column.get("name")) for column in columns]
    numeric = [str(column["name"]) for column in columns if column.get("kind") == "numeric"]
    categorical = [str(column["name"]) for column in columns if column.get("kind") in {"categorical", "boolean"}]
    identifiers = [warning["column"] for warning in warnings if warning["code"] == "possible_identifier"]
    high_missing = [
        warning["column"] for warning in warnings if warning["code"] == "missing_values" and warning["severity"] == "critical"
    ]
    if numeric:
        suggestions.append(
            {
                "title": "Describe the numeric columns",
                "detail": f"Inspect distributions and robust summaries for {', '.join(numeric[:6])}.",
            }
        )
    if len(numeric) >= 2:
        suggestions.append(
            {
                "title": "Check pairwise relationships",
                "detail": "A correlation matrix can suggest which numeric variables move together. Correlation alone does not establish causation.",
            }
        )
    if numeric and categorical:
        suggestions.append(
            {
                "title": "Compare groups",
                "detail": f"Compare {numeric[0]} across levels of {categorical[0]}, and test whether observed differences exceed sampling noise.",
            }
        )
    if identifiers:
        suggestions.append(
            {
                "title": "Set identifiers aside",
                "detail": f"Exclude {', '.join(identifiers[:5])} from summaries that assume each value is a measurement.",
            }
        )
    if high_missing:
        suggestions.append(
            {
                "title": "Investigate missingness",
                "detail": f"{', '.join(high_missing[:5])} are mostly absent. Ask why before imputing; the absence may be the finding.",
            }
        )
    if not suggestions:
        suggestions.append(
            {
                "title": "Start with univariate summaries",
                "detail": f"Compute counts, distributions and missingness for {', '.join(names[:6]) or 'the columns'}.",
            }
        )
    return suggestions


def _summary_statistics(columns: list[dict]) -> tuple[list[dict], list[dict]]:
    numeric_summary = []
    categorical_summary = []
    for column in columns:
        if column.get("kind") == "numeric" and column.get("numeric_details"):
            numeric_summary.append(
                {"column": column["name"], **column["numeric_details"]}
            )
        if column.get("kind") in {"categorical", "boolean", "text"} and column.get("categorical_details"):
            categorical_summary.append(
                {"column": column["name"], "kind": column["kind"], **column["categorical_details"]}
            )
    return numeric_summary, categorical_summary


def _quality_score(warnings: list[dict]) -> int:
    penalty = 0
    for warning in warnings:
        penalty += {"critical": 18, "warning": 6, "info": 1}.get(warning.get("severity"), 1)
    return max(0, min(100, 100 - penalty))


def build_profile(df: pd.DataFrame, *, sample_rows: int = PROFILE_ROWS) -> dict:
    """Build the complete profile payload for one DataFrame."""
    sample, sampled = _sample(df, sample_rows)
    base_columns = profile_dataframe(sample)
    columns = [
        _enhance_column(column, sample.iloc[:, index], len(sample))
        for index, column in enumerate(base_columns)
    ]
    try:
        duplicate_rows = int(sample.duplicated().sum())
    except (TypeError, ValueError):
        duplicate_rows = 0
    missing_cells = int(sample.isna().sum().sum())
    total_cells = max(1, sample.shape[0] * sample.shape[1])
    try:
        memory_bytes = int(sample.memory_usage(deep=True).sum())
    except (TypeError, ValueError):
        memory_bytes = 0
    warnings = quality_warnings(sample, columns)
    numeric_summary, categorical_summary = _summary_statistics(columns)
    quality = {
        "summary": {
            "rows": int(len(sample)),
            "columns": int(sample.shape[1]),
            "total_rows": int(len(df)),
            "missing_cells": missing_cells,
            "missing_pct": round(missing_cells / total_cells * 100, 2),
            "duplicate_rows": duplicate_rows,
            "memory_bytes": memory_bytes,
            "quality_score": _quality_score(warnings),
            "sampled": sampled,
            "sample_rows": int(len(sample)),
        },
        "warnings": warnings,
        "recommendations": _recommendations(columns, warnings),
        "notes": [
            "Warnings describe the data; they are not errors and do not decide what is appropriate for your question.",
            "An association between two columns is not evidence that one causes the other.",
        ],
    }
    return _json(
        {
            "column_statistics": columns,
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "quality_report": quality,
            "sampled_rows": int(len(sample)),
        }
    )
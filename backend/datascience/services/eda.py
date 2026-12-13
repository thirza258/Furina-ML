"""Exploratory data analysis: univariate, bivariate and multivariate views.

The automatic report separates **observations** (things that were measured)
from **hypotheses** (things worth investigating). It never presents a
correlation as a cause and never states that a pattern is real merely because
it is visible in a sample.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from core.ml.io import json_safe
from core.ml.profiling import column_kind

#: Rows used for charts. The full data still drives the summary statistics.
PLOT_SAMPLE = 2000
#: Histogram bins for continuous columns.
HIST_BINS = 30
#: Pairwise scatter plots drawn automatically.
MAX_SCATTER_PAIRS = 6
#: Group comparisons drawn automatically.
MAX_GROUP_COMPARISONS = 5


class EDAError(ValueError):
    """A user-correctable EDA request problem."""


def _selected(df: pd.DataFrame, columns: Iterable[str] | None) -> list[str]:
    if columns is None:
        return [str(column) for column in df.columns]
    names = [str(column) for column in columns]
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise EDAError(f"Column(s) not found: {', '.join(missing)}.")
    return names


def _clean_numeric(series: pd.Series) -> np.ndarray:
    return (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype="float64")
    )


def _histogram(values: np.ndarray, bins: int = HIST_BINS) -> dict:
    if values.size == 0:
        return {"counts": [], "edges": []}
    counts, edges = np.histogram(values, bins="auto" if values.size < 20 else min(bins, 60))
    return {
        "counts": [int(count) for count in counts],
        "edges": [float(edge) for edge in edges],
    }


def _box(values: np.ndarray) -> dict | None:
    if values.size == 0:
        return None
    q1, median, q3 = (float(value) for value in np.quantile(values, [0.25, 0.5, 0.75]))
    iqr = q3 - q1
    lower = float(values[values >= q1 - 1.5 * iqr].min()) if np.any(values >= q1 - 1.5 * iqr) else q1
    upper = float(values[values <= q3 + 1.5 * iqr].max()) if np.any(values <= q3 + 1.5 * iqr) else q3
    return {
        "min": float(values.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(values.max()),
        "whisker_low": lower,
        "whisker_high": upper,
        "outliers": [float(value) for value in values[(values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)][:200]],
    }


def _density(values: np.ndarray) -> dict | None:
    if values.size < 3 or np.unique(values).size < 2:
        return None
    try:
        kde = stats.gaussian_kde(values)
    except (ValueError, np.linalg.LinAlgError):
        return None
    grid = np.linspace(float(values.min()), float(values.max()), 120)
    return {"x": [float(value) for value in grid], "y": [float(value) for value in kde(grid)]}


def _qq(values: np.ndarray) -> dict | None:
    if values.size < 3:
        return None
    try:
        result = stats.probplot(values, dist="norm")
    except (ValueError, TypeError):
        return None
    theoretical = np.asarray(result[0][0], dtype="float64")
    ordered = np.asarray(result[0][1], dtype="float64")
    if theoretical.size > 300:
        indices = np.linspace(0, theoretical.size - 1, 300).astype(int)
        theoretical, ordered = theoretical[indices], ordered[indices]
    return {
        "theoretical": [float(value) for value in theoretical],
        "ordered": [float(value) for value in ordered],
        "slope": float(result[1][0]),
        "intercept": float(result[1][1]),
    }


def _numeric_univariate(series: pd.Series) -> dict:
    values = _clean_numeric(series)
    non_null = int(values.size)
    return {
        "column": str(series.name),
        "kind": "numeric",
        "count": non_null,
        "missing": int(series.isna().sum()),
        "summary": {
            "mean": float(np.mean(values)) if non_null else None,
            "median": float(np.median(values)) if non_null else None,
            "std": float(np.std(values, ddof=1)) if non_null > 1 else None,
            "min": float(values.min()) if non_null else None,
            "max": float(values.max()) if non_null else None,
            "q1": float(np.quantile(values, 0.25)) if non_null else None,
            "q3": float(np.quantile(values, 0.75)) if non_null else None,
            "skewness": float(stats.skew(values, bias=False)) if non_null > 2 else None,
            "kurtosis": float(stats.kurtosis(values, bias=False)) if non_null > 3 else None,
        },
        "histogram": _histogram(values),
        "box": _box(values),
        "density": _density(values),
        "qq": _qq(values),
    }


def _frequency(series: pd.Series, limit: int = 20) -> list[dict]:
    counts = series.dropna().astype(str).value_counts().head(limit)
    return [{"value": str(value)[:120], "count": int(count)} for value, count in counts.items()]


def _categorical_univariate(series: pd.Series, limit: int = 20) -> dict:
    non_null = series.dropna()
    counts = non_null.astype(str).value_counts()
    return {
        "column": str(series.name),
        "kind": column_kind(series),
        "count": int(len(non_null)),
        "missing": int(series.isna().sum()),
        "summary": {
            "unique": int(counts.size),
            "mode": str(counts.index[0]) if len(counts) else None,
            "mode_count": int(counts.iloc[0]) if len(counts) else 0,
            "top_share": float(counts.iloc[0] / len(non_null)) if len(counts) and len(non_null) else None,
        },
        "frequency": _frequency(series, limit),
    }


def _datetime_univariate(series: pd.Series) -> dict:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    valid = parsed.dropna()
    if len(valid) == 0:
        return {"column": str(series.name), "kind": "datetime", "count": 0, "missing": int(series.isna().sum()), "summary": {}, "series": []}
    counts = valid.dt.to_period("M").astype(str).value_counts().sort_index()
    return {
        "column": str(series.name),
        "kind": "datetime",
        "count": int(len(valid)),
        "missing": int(series.isna().sum()),
        "summary": {
            "min": valid.min().isoformat(),
            "max": valid.max().isoformat(),
            "range_days": float((valid.max() - valid.min()).total_seconds() / 86400),
        },
        "series": [{"period": str(period), "count": int(count)} for period, count in counts.items()],
    }


def _scatter(df: pd.DataFrame, x: str, y: str, *, color: str | None = None) -> dict:
    columns = [x, y] + ([color] if color else [])
    frame = df[columns].copy()
    frame[x] = pd.to_numeric(frame[x], errors="coerce")
    frame[y] = pd.to_numeric(frame[y], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[x, y])
    n_total = len(frame)
    if n_total > PLOT_SAMPLE:
        frame = frame.sample(n=PLOT_SAMPLE, random_state=0)
    points = [
        {
            "x": float(row[x]),
            "y": float(row[y]),
            "group": str(row[color]) if color else None,
        }
        for _, row in frame.iterrows()
    ]
    complete = frame.dropna(subset=[x, y])
    trend = None
    if len(complete) >= 3 and complete[x].nunique() > 1:
        slope, intercept = np.polyfit(complete[x].to_numpy(dtype="float64"), complete[y].to_numpy(dtype="float64"), 1)
        trend = {"slope": float(slope), "intercept": float(intercept)}
    coefficient, p_value, n = None, None, n_total
    if n >= 3:
        try:
            result = stats.pearsonr(complete[x], complete[y])
            coefficient, p_value = float(result.statistic), float(result.pvalue)
        except (ValueError, FloatingPointError):
            pass
    return {
        "x": x,
        "y": y,
        "color": color,
        "points": points,
        "n": n,
        "sampled": n_total > PLOT_SAMPLE,
        "trend": trend,
        "pearson": {"coefficient": coefficient, "p_value": p_value, "n": n},
    }


def _group_comparison(df: pd.DataFrame, value: str, group: str, limit: int = 12) -> dict:
    raw = pd.DataFrame(
        {"value": pd.to_numeric(df[value], errors="coerce"), "group": df[group]}
    ).replace([np.inf, -np.inf], np.nan).dropna()
    frame = pd.DataFrame({"value": raw["value"], "group": raw["group"].astype(str)})
    groups = []
    for label, subset in frame.groupby("group"):
        values = subset["value"].to_numpy(dtype="float64")
        if len(values) == 0:
            continue
        groups.append(
            {
                "group": str(label),
                "n": int(len(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    groups.sort(key=lambda item: item["n"], reverse=True)
    return {"value": value, "group": group, "groups": groups[:limit]}


def _crosstab(df: pd.DataFrame, a: str, b: str, limit: int = 10) -> dict:
    frame = df[[a, b]].dropna().astype(str)
    if frame.empty:
        return {"a": a, "b": b, "index": [], "columns": [], "values": []}
    table = pd.crosstab(frame[a], frame[b])
    if table.shape[0] > limit:
        top = table.sum(axis=1).sort_values(ascending=False).head(limit).index
        table = table.loc[top]
    if table.shape[1] > limit:
        top = table.sum(axis=0).sort_values(ascending=False).head(limit).index
        table = table[top]
    return {
        "a": a,
        "b": b,
        "index": [str(value) for value in table.index],
        "columns": [str(value) for value in table.columns],
        "values": table.to_numpy(dtype=int).tolist(),
    }


def _pca(df: pd.DataFrame, numeric: list[str], color: str | None) -> dict | None:
    if len(numeric) < 2:
        return None
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError:  # pragma: no cover - scikit-learn is a core dependency
        return None
    frame = df[numeric + ([color] if color else [])].copy()
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=numeric)
    if len(frame) < 3:
        return None
    sampled = frame.sample(n=min(len(frame), PLOT_SAMPLE), random_state=0)
    matrix = StandardScaler().fit_transform(sampled[numeric].to_numpy(dtype="float64"))
    try:
        model = PCA(n_components=min(2, len(numeric))).fit(matrix)
        points = model.transform(matrix)
    except (ValueError, np.linalg.LinAlgError):
        return None
    result = {
        "columns": numeric,
        "explained_variance_ratio": [float(value) for value in model.explained_variance_ratio_],
        "points": [
            {
                "pc1": float(point[0]),
                "pc2": float(point[1]) if point.size > 1 else 0.0,
                "group": str(sampled.iloc[index][color]) if color else None,
            }
            for index, point in enumerate(points)
        ],
        "loadings": {
            "pc1": [float(value) for value in model.components_[0]],
            "pc2": [float(value) for value in model.components_[1]] if len(model.components_) > 1 else [],
        },
        "sampled": len(frame) > PLOT_SAMPLE,
    }
    if len(matrix) >= 10:
        try:
            from sklearn.cluster import KMeans

            clusters = KMeans(n_clusters=min(3, max(2, len(matrix) // 10)), n_init=10, random_state=0).fit_predict(matrix)
            result["clusters"] = [int(label) for label in clusters]
        except (ValueError, np.linalg.LinAlgError):
            result["clusters"] = None
    return result


def _parallel(df: pd.DataFrame, numeric: list[str], color: str | None) -> dict | None:
    if len(numeric) < 2:
        return None
    frame = df[numeric + ([color] if color else [])].copy()
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=numeric)
    if len(frame) < 3:
        return None
    sample = frame.sample(n=min(len(frame), 150), random_state=0)
    normalized = {}
    for column in numeric:
        values = sample[column].to_numpy(dtype="float64")
        low, high = float(values.min()), float(values.max())
        normalized[column] = ((values - low) / (high - low)).tolist() if high > low else [0.0] * len(values)
    return {
        "columns": numeric,
        "rows": [
            {
                "values": [normalized[column][index] for column in numeric],
                "group": str(sample.iloc[index][color]) if color else None,
            }
            for index in range(len(sample))
        ],
    }


def _anomalies(df: pd.DataFrame, numeric: list[str]) -> list[dict]:
    anomalies: list[dict] = []
    for column in numeric[:30]:
        values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_null = values.dropna()
        if len(non_null) < 4:
            continue
        mean = float(non_null.mean())
        std = float(non_null.std(ddof=1))
        if std == 0:
            continue
        z = (non_null - mean) / std
        extreme = non_null[np.abs(z) > 3]
        if len(extreme):
            anomalies.append(
                {
                    "column": column,
                    "count": int(len(extreme)),
                    "pct": round(len(extreme) / len(non_null) * 100, 2),
                    "threshold": "|z| > 3",
                    "examples": [float(value) for value in extreme.head(10)],
                }
            )
    return anomalies


def _automatic_report(
    df: pd.DataFrame,
    overview: dict,
    univariate: list[dict],
    bivariate: dict,
    anomalies: list[dict],
) -> dict:
    observations: list[dict] = []
    hypotheses: list[dict] = []
    observations.append(
        {
            "text": f"The dataset has {overview['rows']:,} rows and {overview['columns']:,} columns.",
            "evidence": "row and column counts",
        }
    )
    if overview["duplicate_rows"]:
        observations.append(
            {
                "text": f"{overview['duplicate_rows']:,} rows are exact duplicates ({overview['duplicate_pct']:.2f}%).",
                "evidence": "pandas duplicated-row count",
            }
        )
    missing = [item for item in univariate if item.get("missing")]
    if missing:
        worst = sorted(missing, key=lambda item: item["missing"], reverse=True)[:3]
        observations.append(
            {
                "text": "Missing values occur in "
                + ", ".join(f"{item['column']} ({item['missing']:,})" for item in worst)
                + ".",
                "evidence": "per-column missing counts",
            }
        )
    correlations = bivariate.get("correlation", {}).get("pairs", []) if bivariate.get("correlation") else []
    strong = [pair for pair in correlations if pair.get("coefficient") is not None and abs(pair["coefficient"]) >= 0.5][:5]
    for pair in strong:
        observations.append(
            {
                "text": (
                    f"{pair['x']} and {pair['y']} have a {bivariate['correlation']['method']} "
                    f"correlation of {pair['coefficient']:.3f} (n = {pair['n']:,}, "
                    f"p = {pair['p_value']:.4g})."
                ),
                "evidence": "pairwise correlation with pairwise-complete observations",
            }
        )
        hypotheses.append(
            {
                "text": (
                    f"The association between {pair['x']} and {pair['y']} may reflect a common "
                    "driver, a causal path in either direction, or the selection of rows. "
                    "Investigate the data-generating process before acting on it."
                ),
                "status": "hypothesis, not a finding",
            }
        )
    if not strong:
        observations.append({"text": "No pair of numeric columns has |r| >= 0.5 in this analysis.", "evidence": "correlation matrix"})
    for anomaly in anomalies[:3]:
        observations.append(
            {
                "text": f"{anomaly['column']} has {anomaly['count']:,} values beyond 3 standard deviations ({anomaly['pct']:.2f}%).",
                "evidence": "z-score screen",
            }
        )
        hypotheses.append(
            {
                "text": f"Investigate whether the extreme {anomaly['column']} values are data-entry errors, a different population, or genuine rare events.",
                "status": "hypothesis, not a finding",
            }
        )
    high_cardinality = [
        item["column"]
        for item in univariate
        if item["kind"] in {"categorical", "text"} and item["summary"].get("unique", 0) > max(50, 0.5 * overview["rows"])
    ]
    if high_cardinality:
        hypotheses.append(
            {
                "text": f"{', '.join(high_cardinality[:5])} have very many distinct values; check whether they act as identifiers or free text before aggregating.",
                "status": "hypothesis, not a finding",
            }
        )
    return {
        "observations": observations,
        "hypotheses": hypotheses,
        "recommended_investigations": [
            "Confirm how the rows were sampled and whether they are independent.",
            "Inspect the distributions flagged above before choosing a summary statistic.",
            "Choose a statistical test from the study design, not from the p-value you hope to see.",
            "Record the dataset version and every transformation so the analysis can be reproduced.",
        ],
        "disclaimer": "This report is descriptive. It does not establish causation, and automatic suggestions are hypotheses for you to test.",
    }


def run_eda(
    df: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    group_column: str | None = None,
    seed: int = 0,
) -> dict:
    """Run the full EDA pipeline and return one JSON-safe payload."""
    if df is None or df.empty:
        raise EDAError("The dataset has no rows to analyse.")
    selected = _selected(df, columns)
    if not selected:
        raise EDAError("Select at least one column.")
    kinds = {name: column_kind(df[name]) for name in selected}
    numeric = [name for name in selected if kinds[name] == "numeric"]
    categorical = [name for name in selected if kinds[name] in {"categorical", "boolean", "text"}]
    datetimes = [name for name in selected if kinds[name] == "datetime"]
    color = group_column if group_column in df.columns else (categorical[0] if categorical else None)

    univariate: list[dict] = []
    for name in selected:
        if kinds[name] == "numeric":
            univariate.append(_numeric_univariate(df[name]))
        elif kinds[name] == "datetime":
            univariate.append(_datetime_univariate(df[name]))
        else:
            univariate.append(_categorical_univariate(df[name]))

    bivariate: dict[str, Any] = {}
    if len(numeric) >= 2:
        from datascience.services.correlation import correlation_matrix

        bivariate["correlation"] = correlation_matrix(df, columns=numeric, method="pearson")
        pairs = [
            pair
            for pair in bivariate["correlation"]["pairs"]
            if pair.get("coefficient") is not None
        ][:MAX_SCATTER_PAIRS]
        bivariate["scatter"] = [_scatter(df, pair["x"], pair["y"], color=color) for pair in pairs]
    if numeric and categorical:
        bivariate["group_comparisons"] = [
            _group_comparison(df, numeric[0], group) for group in categorical[:MAX_GROUP_COMPARISONS]
        ]
    if len(categorical) >= 2:
        bivariate["crosstabs"] = [
            _crosstab(df, a, b)
            for a, b in list(zip(categorical, categorical[1:]))[:MAX_GROUP_COMPARISONS]
        ]

    multivariate: dict[str, Any] = {}
    if len(numeric) >= 2:
        multivariate["pca"] = _pca(df, numeric, color)
        multivariate["parallel"] = _parallel(df, numeric, color)

    try:
        duplicate_rows = int(df.duplicated().sum())
    except (TypeError, ValueError):
        duplicate_rows = 0
    overview = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "selected_columns": selected,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetimes,
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_rows / len(df) * 100, 2) if len(df) else 0.0,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
    }
    anomalies = _anomalies(df, numeric)
    report = _automatic_report(df, overview, univariate, bivariate, anomalies)
    return json_safe(
        {
            "overview": overview,
            "univariate": univariate,
            "bivariate": bivariate,
            "multivariate": multivariate,
            "anomalies": anomalies,
            "report": report,
            "seed": seed,
            "notes": [
                "Automatic observations are computed from the displayed sample; the full dataset's summary statistics are computed from every available row.",
                "Hypotheses in the report are prompts for investigation, not conclusions.",
                "A chart of a sample is not a test of the full dataset.",
            ],
        }
    )
"""Chart generation for the Visualization Studio.

The server computes the data a chart draws. The browser renders SVG from that
data, which keeps charts accessible, themeable and exportable without a
large client-side charting dependency. The response always includes the
normalized configuration, so a saved chart can be redrawn exactly.

Supported categories follow the PRD: basic, statistical, relationship,
distribution, time-series, geospatial, multivariate and advanced charts.
Anything that cannot be computed honestly (for example a choropleth without
geographic boundaries) returns a clear error instead of an invented picture.
"""

from __future__ import annotations

import io
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from core.ml.io import json_safe
from core.ml.profiling import column_kind

MAX_POINTS = 5000
MAX_CATEGORIES = 60
AGGREGATIONS = {"count", "sum", "mean", "median", "min", "max", "nunique", "std"}


class VisualizationError(ValueError):
    """A user-correctable chart request problem."""


# --------------------------------------------------------------------------- #
# Shared preparation
# --------------------------------------------------------------------------- #
def _filter(frame: pd.DataFrame, filters: Iterable[dict] | None) -> pd.DataFrame:
    for entry in filters or []:
        if not isinstance(entry, dict):
            raise VisualizationError("Each filter must be an object.")
        column = str(entry.get("column") or "")
        if column not in frame.columns:
            raise VisualizationError(f"Filter column '{column}' was not found.")
        operation = str(entry.get("op") or "eq")
        value = entry.get("value")
        series = frame[column]
        try:
            if operation == "eq":
                mask = series == value
            elif operation == "ne":
                mask = series != value
            elif operation == "gt":
                mask = pd.to_numeric(series, errors="coerce") > float(value)
            elif operation == "gte":
                mask = pd.to_numeric(series, errors="coerce") >= float(value)
            elif operation == "lt":
                mask = pd.to_numeric(series, errors="coerce") < float(value)
            elif operation == "lte":
                mask = pd.to_numeric(series, errors="coerce") <= float(value)
            elif operation == "in":
                values = value if isinstance(value, (list, tuple)) else [value]
                mask = series.isin(values)
            elif operation == "contains":
                mask = series.astype("string").str.contains(str(value), regex=False, na=False)
            elif operation == "not_null":
                mask = series.notna()
            elif operation == "is_null":
                mask = series.isna()
            else:
                raise VisualizationError(f"Unknown filter operation '{operation}'.")
        except (TypeError, ValueError):
            raise VisualizationError(f"Filter on '{column}' could not be applied to that value.") from None
        frame = frame.loc[mask.fillna(False)]
    return frame


def _column(frame: pd.DataFrame, name: str | None, *, label: str = "column") -> str:
    if not name:
        raise VisualizationError(f"A {label} is required.")
    if name not in frame.columns:
        raise VisualizationError(f"Column '{name}' was not found.")
    return name


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _category(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name].astype("string").fillna("(missing)")


def _sort_limit(frame: pd.DataFrame, config: dict, value_column: str = "__value") -> pd.DataFrame:
    sort = str(config.get("sort") or "")
    if sort in {"asc", "value_asc"}:
        frame = frame.sort_values(value_column, ascending=True)
    elif sort in {"desc", "value_desc"}:
        frame = frame.sort_values(value_column, ascending=False)
    top_n = config.get("top_n")
    if top_n:
        try:
            top_n = int(top_n)
        except (TypeError, ValueError):
            raise VisualizationError("top_n must be a whole number.") from None
        if top_n < 1:
            raise VisualizationError("top_n must be positive.")
        frame = frame.head(min(top_n, MAX_CATEGORIES))
    return frame


def _aggregate(
    frame: pd.DataFrame,
    x: str,
    y: str | None,
    aggregation: str,
    color: str | None = None,
) -> pd.DataFrame:
    aggregation = str(aggregation or ("count" if y is None else "mean"))
    if aggregation not in AGGREGATIONS:
        raise VisualizationError(f"aggregation must be one of: {', '.join(sorted(AGGREGATIONS))}.")
    if y is None and aggregation != "count":
        raise VisualizationError("Without a y column only count aggregation is available.")
    if y is not None:
        if aggregation != "count":
            frame = frame.assign(**{y: _numeric(frame, y).fillna(np.nan)})
            frame = frame.dropna(subset=[y])
        if frame.empty:
            raise VisualizationError("No rows remain after removing missing values.")
    group_columns = [x] + ([color] if color else [])
    grouped = frame.groupby(group_columns, dropna=False)
    if y is None or aggregation == "count":
        values = grouped.size()
    else:
        values = grouped[y].agg(aggregation)
    result = values.rename("__value").reset_index()
    return result


def _x_axis(frame: pd.DataFrame, name: str) -> pd.Series:
    kind = column_kind(frame[name])
    if kind == "datetime":
        return pd.to_datetime(frame[name], errors="coerce", format="mixed")
    if kind == "numeric":
        return pd.to_numeric(frame[name], errors="coerce")
    return frame[name].astype("string").fillna("(missing)")


def _series_payload(
    aggregated: pd.DataFrame,
    x: str,
    color: str | None,
    *,
    sort: str = "",
    top_n: int | None = None,
) -> dict:
    data = aggregated.copy()
    data["__x"] = data[x].astype("string")
    if sort in {"x", "x_asc"}:
        data = data.sort_values("__x", ascending=True)
    elif sort == "x_desc":
        data = data.sort_values("__x", ascending=False)
    elif sort in {"asc", "value_asc"}:
        data = data.sort_values("__value", ascending=True)
    elif sort in {"desc", "value_desc"}:
        data = data.sort_values("__value", ascending=False)
    if top_n:
        keep = data.groupby("__x")["__value"].sum().nlargest(int(top_n)).index
        data = data[data["__x"].isin(keep)]
    categories = list(dict.fromkeys(data["__x"].tolist()))
    groups = list(dict.fromkeys(data[color].astype("string").tolist())) if color else [None]
    series = []
    for group in groups:
        subset = data if group is None else data[data[color].astype("string") == group]
        mapping = {str(row["__x"]): float(row["__value"]) for _, row in subset.iterrows() if pd.notna(row["__value"])}
        series.append(
            {
                "name": group,
                "points": [{"x": category, "y": mapping.get(category)} for category in categories],
            }
        )
    return {"categories": categories, "series": series}


def _apply_scale(values: list[float], scale: str) -> list[float | None]:
    if scale != "log":
        return [float(value) if math.isfinite(value) else None for value in values]
    return [math.log10(value) if value is not None and value > 0 else None for value in values]


# --------------------------------------------------------------------------- #
# Chart builders
# --------------------------------------------------------------------------- #
def _basic(frame: pd.DataFrame, chart_type: str, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    y = config.get("y")
    y = _column(frame, y, label="y axis") if y else None
    color = config.get("color")
    color = _column(frame, color) if color else None
    aggregation = str(config.get("aggregation") or ("count" if y is None else "mean"))
    aggregated = _aggregate(frame, x, y, aggregation, color)
    payload = _series_payload(
        aggregated, x, color, sort=str(config.get("sort") or ""), top_n=config.get("top_n")
    )
    scale = (config.get("scales") or {}).get("y", "linear")
    for series in payload["series"]:
        series["points"] = [
            {"x": point["x"], "y": _apply_scale([point["y"]], scale)[0] if point["y"] is not None else None}
            for point in series["points"]
        ]
    return {
        "x_label": x,
        "y_label": f"{aggregation}({y})" if y else "count",
        "aggregation": aggregation,
        **payload,
    }


def _pie(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="category")
    y = config.get("y")
    y = _column(frame, y, label="value") if y else None
    aggregation = str(config.get("aggregation") or ("count" if y is None else "sum"))
    aggregated = _aggregate(frame, x, y, aggregation).sort_values("__value", ascending=False)
    top_n = int(config.get("top_n") or 12)
    if len(aggregated) > top_n:
        head = aggregated.head(top_n - 1)
        other = pd.DataFrame({x: ["(other)"], "__value": [aggregated.iloc[top_n - 1 :]["__value"].sum()]})
        aggregated = pd.concat([head, other], ignore_index=True)
    total = float(aggregated["__value"].sum())
    slices = [
        {
            "label": str(row[x]),
            "value": float(row["__value"]),
            "share": float(row["__value"] / total) if total else 0.0,
        }
        for _, row in aggregated.iterrows()
        if pd.notna(row["__value"])
    ]
    return {"category_label": x, "value_label": f"{aggregation}({y})" if y else "count", "slices": slices, "total": total}


def _histogram(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    color = config.get("color")
    color = _column(frame, color) if color else None
    values = _numeric(frame, x).dropna()
    if values.empty:
        raise VisualizationError(f"'{x}' has no numeric values to histogram.")
    bins = int(config.get("bins") or 30)
    bins = max(5, min(bins, 100))
    histograms = []
    if color:
        for group, subset in frame.assign(__value=values).dropna(subset=["__value"]).groupby(color, dropna=False):
            group_values = subset["__value"].to_numpy(dtype="float64")
            counts, edges = np.histogram(group_values, bins=bins)
            histograms.append(
                {
                    "name": str(group),
                    "counts": [int(count) for count in counts],
                    "edges": [float(edge) for edge in edges],
                }
            )
    else:
        counts, edges = np.histogram(values.to_numpy(dtype="float64"), bins=bins)
        histograms.append({"name": None, "counts": [int(count) for count in counts], "edges": [float(edge) for edge in edges]})
    return {
        "x_label": x,
        "y_label": "count",
        "series": histograms,
        "summary": {
            "n": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
        },
    }


def _box_values(values: np.ndarray) -> dict:
    q1, median, q3 = (float(value) for value in np.quantile(values, [0.25, 0.5, 0.75]))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = values[(values >= lower) & (values <= upper)]
    return {
        "min": float(values.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(values.max()),
        "whisker_low": float(inside.min()) if inside.size else q1,
        "whisker_high": float(inside.max()) if inside.size else q3,
        "outliers": [float(value) for value in values[(values < lower) | (values > upper)][:200]],
        "n": int(values.size),
    }


def _box(frame: pd.DataFrame, config: dict) -> dict:
    y = _column(frame, config.get("y") or config.get("x"), label="value")
    x = config.get("x")
    x = _column(frame, x, label="group") if x and x != y else None
    color = config.get("color")
    color = _column(frame, color) if color else None
    values = _numeric(frame, y)
    if values.notna().sum() == 0:
        raise VisualizationError(f"'{y}' has no numeric values.")
    groups = []
    if x:
        working = pd.DataFrame({y: values, "__group": _category(frame, x)})
        if color and color != x:
            working["__color"] = _category(frame, color)
        for group, subset in working.dropna(subset=[y]).groupby("__group", dropna=False):
            stats_payload = _box_values(subset[y].to_numpy(dtype="float64"))
            stats_payload["group"] = str(group)
            groups.append(stats_payload)
    else:
        stats_payload = _box_values(values.dropna().to_numpy(dtype="float64"))
        stats_payload["group"] = y
        groups.append(stats_payload)
    return {"x_label": x or "all data", "y_label": y, "groups": groups}


def _violin(frame: pd.DataFrame, config: dict) -> dict:
    y = _column(frame, config.get("y") or config.get("x"), label="value")
    x = config.get("x")
    x = _column(frame, x, label="group") if x and x != y else None
    values = _numeric(frame, y)
    working = pd.DataFrame({y: values})
    if x:
        working["__group"] = _category(frame, x)
    else:
        working["__group"] = "all data"
    groups = []
    for group, subset in working.dropna(subset=[y]).groupby("__group", dropna=False):
        data = subset[y].to_numpy(dtype="float64")
        if len(data) < 3 or np.unique(data).size < 2:
            continue
        try:
            kde = stats.gaussian_kde(data)
        except (ValueError, np.linalg.LinAlgError):
            continue
        grid = np.linspace(float(data.min()), float(data.max()), 80)
        density = kde(grid)
        groups.append(
            {
                "group": str(group),
                "x": [float(value) for value in grid],
                "density": [float(value) for value in density / density.max()] if density.max() else [],
                "box": _box_values(data),
            }
        )
    if not groups:
        raise VisualizationError("Not enough variation to draw a violin plot.")
    return {"x_label": x or "all data", "y_label": y, "groups": groups}


def _density(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    color = config.get("color")
    color = _column(frame, color) if color else None
    values = _numeric(frame, x)
    working = pd.DataFrame({x: values})
    if color:
        working["__group"] = _category(frame, color)
        groups = list(working.dropna(subset=[x]).groupby("__group", dropna=False))
    else:
        groups = [(None, working.dropna(subset=[x]))]
    series = []
    for group, subset in groups:
        data = subset[x].to_numpy(dtype="float64")
        if len(data) < 3 or np.unique(data).size < 2:
            continue
        try:
            kde = stats.gaussian_kde(data)
        except (ValueError, np.linalg.LinAlgError):
            continue
        grid = np.linspace(float(data.min()), float(data.max()), 150)
        series.append(
            {
                "name": None if group is None else str(group),
                "x": [float(value) for value in grid],
                "y": [float(value) for value in kde(grid)],
            }
        )
    if not series:
        raise VisualizationError("Not enough variation to estimate a density.")
    return {"x_label": x, "y_label": "density", "series": series}


def _scatter(frame: pd.DataFrame, config: dict, *, bubble: bool = False) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    y = _column(frame, config.get("y"), label="y axis")
    color = config.get("color")
    color = _column(frame, color) if color else None
    size = config.get("size") if bubble else None
    size = _column(frame, size, label="size") if size else None
    columns = [x, y] + ([color] if color else []) + ([size] if size else [])
    working = frame[columns].copy()
    working[x] = pd.to_numeric(working[x], errors="coerce")
    working[y] = pd.to_numeric(working[y], errors="coerce")
    if size:
        working[size] = pd.to_numeric(working[size], errors="coerce")
    working = working.replace([np.inf, -np.inf], np.nan).dropna(subset=[x, y])
    n_total = len(working)
    if n_total == 0:
        raise VisualizationError("No complete numeric pairs are available.")
    if n_total > MAX_POINTS:
        working = working.sample(n=MAX_POINTS, random_state=0)
    size_max = float(working[size].max()) if size and working[size].notna().any() else None
    points = [
        {
            "x": float(row[x]),
            "y": float(row[y]),
            "group": str(row[color]) if color else None,
            "size": float(row[size]) if size and pd.notna(row[size]) else None,
        }
        for _, row in working.iterrows()
    ]
    trend = None
    if float(working[x].nunique()) > 1:
        slope, intercept = np.polyfit(working[x].to_numpy(dtype="float64"), working[y].to_numpy(dtype="float64"), 1)
        trend = {"slope": float(slope), "intercept": float(intercept)}
    correlation = None
    if n_total >= 3:
        try:
            result = stats.pearsonr(working[x], working[y])
            correlation = {"coefficient": float(result.statistic), "p_value": float(result.pvalue)}
        except (ValueError, FloatingPointError):
            pass
    return {
        "x_label": x,
        "y_label": y,
        "color_label": color,
        "size_label": size,
        "size_max": size_max,
        "points": points,
        "returned": len(points),
        "total": n_total,
        "sampled": n_total > MAX_POINTS,
        "trend": trend,
        "correlation": correlation,
    }


def _heatmap(frame: pd.DataFrame, config: dict) -> dict:
    x = config.get("x")
    y = config.get("y")
    value = config.get("y_value") or config.get("value")
    if not x and not y:
        # Correlation heatmap is the useful default.
        numeric = [str(column) for column in frame.columns if column_kind(frame[column]) == "numeric"]
        if len(numeric) < 2:
            raise VisualizationError("A heatmap needs two columns, or at least two numeric columns for a correlation matrix.")
        matrix = frame[numeric].apply(pd.to_numeric, errors="coerce").corr()
        return {
            "mode": "correlation",
            "x_labels": numeric,
            "y_labels": numeric,
            "values": matrix.to_numpy().tolist(),
            "min": -1,
            "max": 1,
        }
    x = _column(frame, x, label="x axis")
    y = _column(frame, y, label="y axis")
    value = _column(frame, value, label="value") if value else None
    aggregation = str(config.get("aggregation") or ("count" if value is None else "mean"))
    working = frame.copy()
    working["__x"] = _category(frame, x)
    working["__y"] = _category(frame, y)
    if value:
        working["__value"] = _numeric(frame, value)
        if aggregation != "count":
            working = working.dropna(subset=["__value"])
    else:
        working["__value"] = 1.0
        aggregation = "count"
    pivot = working.pivot_table(index="__y", columns="__x", values="__value", aggfunc=aggregation, fill_value=0)
    if pivot.shape[0] > MAX_CATEGORIES:
        pivot = pivot.loc[pivot.sum(axis=1).nlargest(MAX_CATEGORIES).index]
    if pivot.shape[1] > MAX_CATEGORIES:
        pivot = pivot[pivot.sum(axis=0).nlargest(MAX_CATEGORIES).index]
    values = pivot.to_numpy(dtype="float64")
    return {
        "mode": "matrix",
        "x_label": x,
        "y_label": y,
        "value_label": f"{aggregation}({value})" if value else "count",
        "x_labels": [str(column) for column in pivot.columns],
        "y_labels": [str(index) for index in pivot.index],
        "values": values.tolist(),
        "min": float(np.nanmin(values)) if values.size else 0,
        "max": float(np.nanmax(values)) if values.size else 0,
    }


def _ecdf(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    color = config.get("color")
    color = _column(frame, color) if color else None
    values = _numeric(frame, x)
    working = pd.DataFrame({x: values})
    if color:
        working["__group"] = _category(frame, color)
        groups = list(working.dropna(subset=[x]).groupby("__group", dropna=False))
    else:
        groups = [(None, working.dropna(subset=[x]))]
    series = []
    for group, subset in groups:
        data = np.sort(subset[x].to_numpy(dtype="float64"))
        if data.size == 0:
            continue
        steps = 500
        if data.size > steps:
            indices = np.linspace(0, data.size - 1, steps).astype(int)
            data = data[indices]
        series.append(
            {
                "name": None if group is None else str(group),
                "x": [float(value) for value in data],
                "y": [(index + 1) / data.size for index in range(data.size)],
            }
        )
    if not series:
        raise VisualizationError("No numeric values are available for an ECDF.")
    return {"x_label": x, "y_label": "cumulative proportion", "series": series}


def _qq(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="x axis")
    values = _numeric(frame, x).dropna().to_numpy(dtype="float64")
    if values.size < 3:
        raise VisualizationError("At least three numeric values are needed for a Q-Q plot.")
    result = stats.probplot(values, dist="norm")
    theoretical = np.asarray(result[0][0])[:1000]
    ordered = np.asarray(result[0][1])[:1000]
    return {
        "x_label": "theoretical normal quantiles",
        "y_label": x,
        "points": [{"x": float(a), "y": float(b)} for a, b in zip(theoretical, ordered)],
        "reference": {"slope": float(result[1][0]), "intercept": float(result[1][1])},
    }


def _pairplot(frame: pd.DataFrame, config: dict) -> dict:
    columns = config.get("columns")
    if not columns:
        columns = [str(column) for column in frame.columns if column_kind(frame[column]) == "numeric"][:4]
    columns = [str(column) for column in columns][:5]
    if len(columns) < 2:
        raise VisualizationError("A pair plot needs at least two numeric columns.")
    numeric = pd.DataFrame({column: _numeric(frame, column) for column in columns}).dropna()
    if len(numeric) == 0:
        raise VisualizationError("No complete rows remain.")
    sample = numeric.sample(n=min(len(numeric), 500), random_state=0)
    variables = []
    for column in columns:
        values = frame[column].pipe(lambda s: pd.to_numeric(s, errors="coerce")).dropna().to_numpy(dtype="float64")
        counts, edges = np.histogram(values, bins=20)
        variables.append({"name": column, "histogram": {"counts": counts.tolist(), "edges": edges.tolist()}})
    cells = []
    for row in columns:
        for column in columns:
            if row == column:
                cells.append({"row": row, "column": column, "diagonal": True})
                continue
            cells.append(
                {
                    "row": row,
                    "column": column,
                    "points": [
                        {"x": float(point[column]), "y": float(point[row])}
                        for _, point in sample.iterrows()
                    ],
                }
            )
    return {"variables": variables, "cells": cells, "sampled": len(numeric) > len(sample)}


def _parallel(frame: pd.DataFrame, config: dict) -> dict:
    columns = config.get("columns")
    if not columns:
        columns = [str(column) for column in frame.columns if column_kind(frame[column]) == "numeric"][:6]
    columns = [str(column) for column in columns][:8]
    if len(columns) < 2:
        raise VisualizationError("Parallel coordinates need at least two numeric columns.")
    color = config.get("color")
    color = _column(frame, color) if color else None
    working = pd.DataFrame({column: _numeric(frame, column) for column in columns}).dropna()
    if color:
        working["__group"] = _category(frame, color)
    if working.empty:
        raise VisualizationError("No complete rows remain.")
    sample = working.sample(n=min(len(working), 300), random_state=0)
    normalized = {}
    for column in columns:
        values = sample[column].to_numpy(dtype="float64")
        low, high = float(values.min()), float(values.max())
        normalized[column] = ((values - low) / (high - low)).tolist() if high > low else [0.5] * len(values)
    return {
        "dimensions": columns,
        "rows": [
            {
                "values": [normalized[column][index] for column in columns],
                "group": str(sample.iloc[index]["__group"]) if color else None,
            }
            for index in range(len(sample))
        ],
    }


def _radar(frame: pd.DataFrame, config: dict) -> dict:
    categories = _column(frame, config.get("x"), label="category")
    values = config.get("y")
    values = _column(frame, values, label="value") if values else None
    aggregation = str(config.get("aggregation") or ("count" if values is None else "mean"))
    aggregated = _aggregate(frame, categories, values, aggregation)
    aggregated = aggregated.sort_values("__value", ascending=False).head(12)
    maximum = float(aggregated["__value"].max()) if len(aggregated) else 1.0
    return {
        "indicators": [
            {"name": str(row[categories]), "max": maximum}
            for _, row in aggregated.iterrows()
        ],
        "series": [
            {
                "name": str(values or "count"),
                "values": [float(row["__value"]) for _, row in aggregated.iterrows()],
            }
        ],
    }


def _sankey(frame: pd.DataFrame, config: dict) -> dict:
    source = _column(frame, config.get("x") or config.get("source"), label="source")
    target = _column(frame, config.get("y") or config.get("target"), label="target")
    value = config.get("value")
    value = _column(frame, value, label="value") if value else None
    working = pd.DataFrame({"source": _category(frame, source), "target": _category(frame, target)})
    working["__value"] = _numeric(frame, value).fillna(0) if value else 1.0
    links_data = working.groupby(["source", "target"], dropna=False)["__value"].sum().reset_index()
    nodes = sorted(set(links_data["source"]) | set(links_data["target"]))
    return {
        "nodes": [{"name": str(node)} for node in nodes],
        "links": [
            {"source": str(row["source"]), "target": str(row["target"]), "value": float(row["__value"])}
            for _, row in links_data.iterrows()
            if row["__value"] > 0
        ],
        "source_label": source,
        "target_label": target,
    }


def _hierarchy(frame: pd.DataFrame, config: dict, *, sunburst: bool) -> dict:
    path_columns = config.get("path") or ([config.get("x")] if config.get("x") else [])
    if isinstance(path_columns, str):
        path_columns = [path_columns]
    path_columns = [str(column) for column in path_columns if column]
    if not path_columns:
        raise VisualizationError("Choose at least one hierarchy column.")
    for column in path_columns:
        _column(frame, column)
    value = config.get("value")
    value = _column(frame, value, label="value") if value else None
    working = frame.copy()
    for column in path_columns:
        working[column] = _category(working, column)
    working["__value"] = _numeric(working, value).fillna(0) if value else 1.0
    grouped = working.groupby(path_columns, dropna=False)["__value"].sum().reset_index()
    grouped = grouped.sort_values("__value", ascending=False).head(200)
    nodes: list[dict] = []
    for _, row in grouped.iterrows():
        prefix: list[str] = []
        for column in path_columns:
            prefix = prefix + [str(row[column])]
            node = next((item for item in nodes if item["path"] == prefix), None)
            if node is None:
                nodes.append({"path": prefix, "name": str(row[column]), "value": 0.0})
                node = nodes[-1]
            node["value"] += float(row["__value"])
    return {
        "mode": "sunburst" if sunburst else "treemap",
        "nodes": nodes,
        "value_label": value or "count",
    }


def _candlestick(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x"), label="date")
    open_column = _column(frame, config.get("open"), label="open")
    high_column = _column(frame, config.get("high"), label="high")
    low_column = _column(frame, config.get("low"), label="low")
    close_column = _column(frame, config.get("close") or config.get("y"), label="close")
    working = pd.DataFrame(
        {
            "date": pd.to_datetime(frame[x], errors="coerce", format="mixed"),
            "open": _numeric(frame, open_column),
            "high": _numeric(frame, high_column),
            "low": _numeric(frame, low_column),
            "close": _numeric(frame, close_column),
        }
    ).dropna()
    if working.empty:
        raise VisualizationError("No complete OHLC rows remain.")
    working = working.sort_values("date").tail(500)
    return {
        "x_label": x,
        "candles": [
            {
                "date": row["date"].date().isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
            for _, row in working.iterrows()
        ],
    }


def _seasonal(frame: pd.DataFrame, config: dict) -> dict:
    x = _column(frame, config.get("x") or config.get("date"), label="date")
    y = _column(frame, config.get("y"), label="value")
    working = pd.DataFrame(
        {
            "date": pd.to_datetime(frame[x], errors="coerce", format="mixed"),
            "value": _numeric(frame, y),
        }
    ).dropna()
    if len(working) < 24:
        raise VisualizationError("Seasonal decomposition needs at least 24 time points.")
    series = working.set_index("date")["value"].sort_index().resample("MS").mean().interpolate()
    trend = series.rolling(12, center=True, min_periods=6).mean()
    detrended = series - trend
    seasonal = detrended.groupby(detrended.index.month).transform("mean")
    residual = series - trend - seasonal
    return {
        "x_label": x,
        "y_label": y,
        "observed": _time_series(series),
        "trend_series": _time_series(trend),
        "seasonal": _time_series(seasonal),
        "residual": _time_series(residual),
        "period": "monthly",
        "notes": [
            "Classical additive decomposition: monthly mean, 12-month centred rolling trend, month-of-year seasonal component.",
            "Decomposition describes the series; it does not identify the mechanism behind the pattern.",
        ],
    }


def _time_series(series: pd.Series) -> list[dict]:
    return [
        {"date": index.date().isoformat(), "value": float(value)}
        for index, value in series.items()
        if pd.notna(value)
    ]


def _geo(frame: pd.DataFrame, config: dict, *, density: bool) -> dict:
    lat = _column(frame, config.get("lat"), label="latitude")
    lon = _column(frame, config.get("lon"), label="longitude")
    value = config.get("value")
    value = _column(frame, value, label="value") if value else None
    working = pd.DataFrame(
        {"lat": _numeric(frame, lat), "lon": _numeric(frame, lon)}
    )
    if value:
        working["value"] = _numeric(frame, value)
    working = working.replace([np.inf, -np.inf], np.nan)
    working = working.dropna(subset=["lat", "lon"])
    working = working[
        working["lat"].between(-90, 90) & working["lon"].between(-180, 180)
    ]
    if working.empty:
        raise VisualizationError("No valid latitude/longitude pairs were found.")
    sample = working.sample(n=min(len(working), MAX_POINTS), random_state=0)
    bounds = {
        "min_lat": float(working["lat"].min()),
        "max_lat": float(working["lat"].max()),
        "min_lon": float(working["lon"].min()),
        "max_lon": float(working["lon"].max()),
    }
    if bounds["min_lat"] == bounds["max_lat"]:
        bounds["min_lat"] -= 0.5
        bounds["max_lat"] += 0.5
    if bounds["min_lon"] == bounds["max_lon"]:
        bounds["min_lon"] -= 0.5
        bounds["max_lon"] += 0.5
    payload = {
        "lat_label": lat,
        "lon_label": lon,
        "value_label": value,
        "points": [
            {
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "value": float(row["value"]) if value and pd.notna(row["value"]) else None,
            }
            for _, row in sample.iterrows()
        ],
        "bounds": bounds,
        "sampled": len(working) > len(sample),
    }
    if density:
        lat_bins = np.linspace(payload["bounds"]["min_lat"], payload["bounds"]["max_lat"], 25)
        lon_bins = np.linspace(payload["bounds"]["min_lon"], payload["bounds"]["max_lon"], 25)
        counts, _, _ = np.histogram2d(
            working["lat"], working["lon"], bins=[lat_bins, lon_bins]
        )
        payload["cells"] = [
            {
                "lat": float((lat_bins[row] + lat_bins[row + 1]) / 2),
                "lon": float((lon_bins[column] + lon_bins[column + 1]) / 2),
                "count": int(counts[row, column]),
            }
            for row in range(counts.shape[0])
            for column in range(counts.shape[1])
            if counts[row, column] > 0
        ]
    return payload


def _network(frame: pd.DataFrame, config: dict) -> dict:
    source = _column(frame, config.get("x") or config.get("source"), label="source")
    target = _column(frame, config.get("y") or config.get("target"), label="target")
    value = config.get("value")
    value = _column(frame, value, label="weight") if value else None
    working = pd.DataFrame({"source": _category(frame, source), "target": _category(frame, target)})
    working["__weight"] = _numeric(frame, value).fillna(1.0) if value else 1.0
    edges = working.groupby(["source", "target"], dropna=False)["__weight"].sum().reset_index()
    degree: dict[str, float] = {}
    for _, row in edges.iterrows():
        degree[str(row["source"])] = degree.get(str(row["source"]), 0) + float(row["__weight"])
        degree[str(row["target"])] = degree.get(str(row["target"]), 0) + float(row["__weight"])
    nodes = sorted(degree)
    return {
        "nodes": [{"name": node, "degree": degree[node]} for node in nodes],
        "links": [
            {"source": str(row["source"]), "target": str(row["target"]), "weight": float(row["__weight"])}
            for _, row in edges.iterrows()
        ],
    }


BUILDERS = {
    "bar": lambda frame, config: _basic(frame, "bar", config),
    "line": lambda frame, config: _basic(frame, "line", config),
    "area": lambda frame, config: _basic(frame, "area", config),
    "pie": _pie,
    "donut": _pie,
    "histogram": _histogram,
    "box": _box,
    "violin": _violin,
    "density": _density,
    "kde": _density,
    "scatter": lambda frame, config: _scatter(frame, config),
    "bubble": lambda frame, config: _scatter(frame, config, bubble=True),
    "heatmap": _heatmap,
    "ecdf": _ecdf,
    "qq": _qq,
    "pairplot": _pairplot,
    "parallel": _parallel,
    "radar": _radar,
    "sankey": _sankey,
    "treemap": lambda frame, config: _hierarchy(frame, config, sunburst=False),
    "sunburst": lambda frame, config: _hierarchy(frame, config, sunburst=True),
    "candlestick": _candlestick,
    "seasonal": _seasonal,
    "geo_point": lambda frame, config: _geo(frame, config, density=False),
    "geo_density": lambda frame, config: _geo(frame, config, density=True),
    "network": _network,
}


def build_chart(df: pd.DataFrame, chart_type: str, config: dict | None = None) -> dict:
    """Build the data payload for one chart."""
    config = dict(config or {})
    chart_type = str(chart_type or "").lower()
    if chart_type not in BUILDERS:
        raise VisualizationError(
            f"Unknown chart type '{chart_type}'. Choose one of: {', '.join(sorted(BUILDERS))}."
        )
    if df is None or df.empty:
        raise VisualizationError("The dataset has no rows to chart.")
    if config.get("color") and config.get("color") in {config.get("x"), config.get("y")}:
        # Colour that duplicates an axis adds no encoding and can make a
        # groupby use the same column twice.
        config.pop("color", None)
    filtered = _filter(df, config.get("filters"))
    if filtered.empty:
        raise VisualizationError("The filters removed every row.")
    payload = BUILDERS[chart_type](filtered, config)
    title = str(config.get("title") or "").strip()
    return json_safe(
        {
            "chart_type": chart_type,
            "title": title or f"{chart_type.replace('_', ' ').title()} chart",
            "configuration": config,
            "data": payload,
            "notes": [
                "This chart is computed from the selected dataset version.",
                "Visual patterns suggest questions; they do not prove relationships or causation.",
            ]
            + (
                ["The scatter plot shows a sample when the dataset has more rows than the plot limit."]
                if payload.get("sampled")
                else []
            ),
        }
    )


# --------------------------------------------------------------------------- #
# Server-side export
# --------------------------------------------------------------------------- #
def _draw_chart(chart: dict, figure, axes) -> None:
    """Draw a supported chart onto matplotlib axes (shared by SVG and PNG)."""
    chart_type = chart.get("chart_type")
    data = chart.get("data", {})
    if chart_type in {"bar", "line", "area"}:
        categories = data.get("categories", [])
        positions = np.arange(len(categories))
        for series in data.get("series", []):
            values = [point.get("y") or 0 for point in series.get("points", [])]
            label = series.get("name") or data.get("y_label") or "value"
            if chart_type == "bar":
                axes.bar(positions, values, label=label)
            elif chart_type == "line":
                axes.plot(positions, values, marker="o", label=label)
            else:
                axes.fill_between(positions, values, label=label, alpha=0.4)
        axes.set_xticks(positions)
        axes.set_xticklabels(categories, rotation=45, ha="right")
        if len(data.get("series", [])) > 1:
            axes.legend()
    elif chart_type in {"histogram", "kde", "density", "ecdf"}:
        for series in data.get("series", []):
            if "edges" in series:
                axes.stairs(series["counts"], series["edges"], label=series.get("name") or "all")
            elif "x" in series and "y" in series:
                axes.plot(series["x"], series["y"], label=series.get("name") or "all")
        if len(data.get("series", [])) > 1:
            axes.legend()
    elif chart_type in {"scatter", "bubble"}:
        points = data.get("points", [])
        axes.scatter([point["x"] for point in points], [point["y"] for point in points], s=10, alpha=0.6)
        trend = data.get("trend")
        if trend and points:
            xs = np.linspace(min(point["x"] for point in points), max(point["x"] for point in points), 50)
            axes.plot(xs, trend["slope"] * xs + trend["intercept"], color="#B3261E")
    elif chart_type == "box":
        groups = data.get("groups", [])
        if groups:
            axes.boxplot(
                [[group["whisker_low"], group["q1"], group["median"], group["q3"], group["whisker_high"]] for group in groups],
                labels=[group["group"] for group in groups],
            )
    elif chart_type == "violin":
        groups = data.get("groups", [])
        for index, group in enumerate(groups):
            if group.get("x") and group.get("density"):
                axes.fill_betweenx(group["x"], index, index + np.asarray(group["density"]) * 0.4, alpha=0.3)
        axes.set_xticks(range(len(groups)))
        axes.set_xticklabels([group.get("group", "") for group in groups])
    elif chart_type == "qq":
        points = data.get("points", [])
        axes.scatter([point["x"] for point in points], [point["y"] for point in points], s=10, alpha=0.6)
        reference = data.get("reference")
        if reference and points:
            xs = np.linspace(min(point["x"] for point in points), max(point["x"] for point in points), 50)
            axes.plot(xs, reference["slope"] * xs + reference["intercept"], color="#B3261E")
    elif chart_type in {"pie", "donut"}:
        slices = data.get("slices", [])
        if slices:
            axes.pie(
                [item["value"] for item in slices],
                labels=[item["label"] for item in slices],
                autopct="%1.1f%%",
            )
    elif chart_type == "heatmap":
        values = np.asarray(data.get("values", []), dtype="float64")
        image = axes.imshow(values, aspect="auto", cmap="Blues")
        axes.set_xticks(range(len(data.get("x_labels", []))))
        axes.set_xticklabels(data.get("x_labels", []), rotation=45, ha="right")
        axes.set_yticks(range(len(data.get("y_labels", []))))
        axes.set_yticklabels(data.get("y_labels", []))
        figure.colorbar(image, ax=axes)
    elif chart_type == "candlestick":
        candles = data.get("candles", [])
        for index, candle in enumerate(candles):
            up = candle["close"] >= candle["open"]
            color = "#1F7A5A" if up else "#B3261E"
            axes.plot([index, index], [candle["low"], candle["high"]], color=color, linewidth=1)
            axes.bar(index, max(abs(candle["close"] - candle["open"]), 1e-9), bottom=min(candle["open"], candle["close"]), color=color, width=0.6)
    else:
        raise VisualizationError(
            f"Server-side export is not implemented for '{chart_type}'. Use the browser export instead."
        )
    axes.set_title(chart.get("title") or chart_type)


def _render(chart: dict, export_format: str, *, width: float, height: float) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(width, height))
    buffer = io.BytesIO()
    try:
        _draw_chart(chart, figure, axes)
        figure.tight_layout()
        if export_format == "svg":
            figure.savefig(buffer, format="svg", bbox_inches="tight")
        else:
            figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return buffer.getvalue()


def render_svg(chart: dict, *, width: float = 10, height: float = 6) -> bytes:
    """Render a supported chart to SVG with matplotlib."""
    return _render(chart, "svg", width=width, height=height)


def render_png(chart: dict, *, width: float = 10, height: float = 6) -> bytes:
    """Render a supported chart to PNG with matplotlib."""
    return _render(chart, "png", width=width, height=height)

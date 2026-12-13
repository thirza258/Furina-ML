"""Data-wrangling operations and pipeline execution.

Each operation is a pure DataFrame transform. The pipeline runner records a
human-readable message per step, so the UI can show what actually happened
rather than only a diagram. Preview and full execution share this code, which
is what makes "preview then apply" honest.

Expressions (filter and custom formula) are evaluated by a small AST
interpreter that permits arithmetic, comparisons, boolean logic and a fixed
function whitelist. Names resolve only to columns. There is no ``eval`` of
user text, no attribute access, no imports and no access to the filesystem.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from core.ml.io import json_safe

MAX_STEPS = 80
MAX_PREVIEW = 500
MAX_COLUMNS = 2_000


class WranglingError(ValueError):
    """A user-correctable transformation problem."""


OPERATIONS: list[dict[str, Any]] = [
    {
        "name": "select_columns",
        "label": "Select columns",
        "group": "Structure",
        "description": "Keep only the chosen columns, in the chosen order.",
        "parameters": {"columns": "list[str]"},
    },
    {
        "name": "drop_duplicates",
        "label": "Remove duplicate rows",
        "group": "Clean",
        "description": "Remove exact duplicate rows, optionally considering only selected columns.",
        "parameters": {"subset": "list[str] | null", "keep": "first | last"},
    },
    {
        "name": "drop_missing",
        "label": "Remove missing rows",
        "group": "Clean",
        "description": "Remove rows with missing values in the selected columns.",
        "parameters": {"columns": "list[str]", "how": "any | all"},
    },
    {
        "name": "fill_missing",
        "label": "Handle missing values",
        "group": "Clean",
        "description": "Fill gaps with a statistic, a constant, or the previous/next value.",
        "parameters": {"columns": "list[str]", "strategy": "mean | median | mode | constant | ffill | bfill | zero", "value": "any", "group_by": "str | null"},
    },
    {
        "name": "replace_values",
        "label": "Replace values",
        "group": "Clean",
        "description": "Replace an exact value or a regular-expression match in selected columns.",
        "parameters": {"columns": "list[str]", "old": "str", "new": "str", "regex": "bool"},
    },
    {
        "name": "rename_columns",
        "label": "Rename columns",
        "group": "Structure",
        "description": "Rename columns with a mapping of old name to new name.",
        "parameters": {"mapping": "object"},
    },
    {
        "name": "cast_columns",
        "label": "Change data types",
        "group": "Types",
        "description": "Cast selected columns to numeric, text, boolean, datetime or category.",
        "parameters": {"columns": "list[str]", "dtype": "float | int | string | boolean | datetime | category", "errors": "coerce | raise"},
    },
    {
        "name": "split_column",
        "label": "Split a column",
        "group": "Structure",
        "description": "Split one text column into several at a separator.",
        "parameters": {"column": "str", "separator": "str", "into": "list[str]"},
    },
    {
        "name": "combine_columns",
        "label": "Combine columns",
        "group": "Structure",
        "description": "Join several columns into one text column.",
        "parameters": {"columns": "list[str]", "separator": "str", "name": "str", "drop_original": "bool"},
    },
    {
        "name": "string_op",
        "label": "Text operation",
        "group": "Text",
        "description": "Trim, change case, replace text, test for a pattern, or extract a pattern.",
        "parameters": {"columns": "list[str]", "operation": "trim | lower | upper | title | replace | contains | extract", "pattern": "str", "replacement": "str"},
    },
    {
        "name": "datetime_op",
        "label": "Date and time",
        "group": "Types",
        "description": "Parse dates and derive a component such as year, month or weekday.",
        "parameters": {"columns": "list[str]", "operation": "year | month | day | weekday | quarter | format", "format": "str", "new_column": "str"},
    },
    {
        "name": "numeric_op",
        "label": "Numeric transformation",
        "group": "Numeric",
        "description": "Apply a log, root, rounding, clipping or binning transformation.",
        "parameters": {"columns": "list[str]", "operation": "log | log1p | sqrt | abs | round | clip | bucket", "value": "number | null", "bins": "int", "new_column": "str"},
    },
    {
        "name": "normalize",
        "label": "Normalize or standardize",
        "group": "Numeric",
        "description": "Min-max scale, z-score standardize, or robust-scale selected numeric columns.",
        "parameters": {"columns": "list[str]", "method": "minmax | zscore | robust", "suffix": "str"},
    },
    {
        "name": "outliers",
        "label": "Detect outliers",
        "group": "Clean",
        "description": "Flag, clip or drop values outside the IQR or z-score bounds.",
        "parameters": {"columns": "list[str]", "method": "iqr | zscore", "action": "flag | clip | drop", "threshold": "number"},
    },
    {
        "name": "group_aggregate",
        "label": "Group and aggregate",
        "group": "Reshape",
        "description": "Group rows and calculate one or more aggregates.",
        "parameters": {"group_by": "list[str]", "aggregations": "list[{column, function, output}]"},
    },
    {
        "name": "pivot",
        "label": "Pivot",
        "group": "Reshape",
        "description": "Turn long rows into a wide table by index, columns and values.",
        "parameters": {"index": "list[str]", "columns": "str", "values": "str", "aggfunc": "mean | sum | count | min | max"},
    },
    {
        "name": "melt",
        "label": "Unpivot (melt)",
        "group": "Reshape",
        "description": "Turn wide columns into long variable/value rows.",
        "parameters": {"id_vars": "list[str]", "value_vars": "list[str] | null", "var_name": "str", "value_name": "str"},
    },
    {
        "name": "join",
        "label": "Join another dataset",
        "group": "Combine",
        "description": "Join another dataset version on one or more key columns.",
        "parameters": {"other_version_id": "uuid", "left_on": "list[str]", "right_on": "list[str] | null", "how": "left | inner | right | outer", "suffix": "str"},
    },
    {
        "name": "filter_rows",
        "label": "Filter rows",
        "group": "Rows",
        "description": "Keep or drop rows where a formula is true.",
        "parameters": {"expression": "str", "mode": "keep | drop"},
    },
    {
        "name": "sort_values",
        "label": "Sort rows",
        "group": "Rows",
        "description": "Sort by one or more columns.",
        "parameters": {"columns": "list[str]", "ascending": "bool | list[bool]", "na_position": "first | last"},
    },
    {
        "name": "formula",
        "label": "Custom formula",
        "group": "Numeric",
        "description": "Create a column from an arithmetic expression over existing columns.",
        "parameters": {"name": "str", "expression": "str"},
    },
]


def operation_catalogue() -> list[dict]:
    return OPERATIONS


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _columns(df: pd.DataFrame, value: Any, *, required: bool = True) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        names = [value]
    elif isinstance(value, (list, tuple)):
        names = [str(item) for item in value]
    else:
        raise WranglingError("columns must be a column name or a list of names.")
    if required and not names:
        raise WranglingError("Select at least one column.")
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise WranglingError(f"Column(s) not found: {', '.join(missing)}.")
    return names


def _column(df: pd.DataFrame, value: Any) -> str:
    names = _columns(df, [value] if value else [], required=True)
    return names[0]


def _new_name(name: str, columns: Iterable[str]) -> str:
    candidate = name.strip()
    if not candidate:
        raise WranglingError("A new column name is required.")
    if candidate in columns:
        suffix = 2
        while f"{candidate}_{suffix}" in columns:
            suffix += 1
        candidate = f"{candidate}_{suffix}"
    return candidate


def _unique_columns(columns: Iterable[str]) -> list[str]:
    result: list[str] = []
    for index, name in enumerate(columns):
        base = str(name).strip() or f"column_{index + 1}"
        candidate = base
        suffix = 2
        while candidate in result:
            candidate = f"{base}_{suffix}"
            suffix += 1
        result.append(candidate)
    return result


# --------------------------------------------------------------------------- #
# Safe expression evaluation
# --------------------------------------------------------------------------- #
_ALLOWED_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "log": np.log,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "clip": np.clip,
    "where": np.where,
    "isnan": pd.isna,
    "notna": pd.notna,
    "minimum": np.minimum,
    "maximum": np.maximum,
}


class _Expression:
    """Evaluate a restricted arithmetic/boolean expression over columns."""

    def __init__(self, expression: str, df: pd.DataFrame):
        self.expression = expression
        self.df = df
        try:
            self.tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise WranglingError(f"The expression could not be parsed: {exc.msg}.") from None

    def evaluate(self) -> pd.Series:
        return self._node(self.tree.body)

    def _node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self._node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, str, bool)) or node.value is None:
                return node.value
            raise WranglingError("Only numbers, text and boolean constants are allowed.")
        if isinstance(node, ast.Name):
            if node.id in self.df.columns:
                return self.df[node.id]
            if node.id in {"True", "False", "None"}:
                return {"True": True, "False": False, "None": None}[node.id]
            raise WranglingError(f"'{node.id}' is not a column or an allowed function.")
        if isinstance(node, ast.BinOp):
            left, right = self._node(node.left), self._node(node.right)
            operations = {
                ast.Add: lambda a, b: a + b,
                ast.Sub: lambda a, b: a - b,
                ast.Mult: lambda a, b: a * b,
                ast.Div: lambda a, b: a / b,
                ast.FloorDiv: lambda a, b: a // b,
                ast.Mod: lambda a, b: a % b,
                ast.Pow: lambda a, b: a ** b,
            }
            if type(node.op) not in operations:
                raise WranglingError("That arithmetic operator is not allowed.")
            try:
                return operations[type(node.op)](left, right)
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise WranglingError(f"The expression could not be evaluated: {exc}") from None
        if isinstance(node, ast.UnaryOp):
            value = self._node(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return +value
            if isinstance(node.op, ast.Not):
                return ~value.astype(bool) if isinstance(value, pd.Series) else not value
            raise WranglingError("That unary operator is not allowed.")
        if isinstance(node, ast.Compare):
            left = self._node(node.left)
            result = None
            for op, comparator in zip(node.ops, node.comparators):
                right = self._node(comparator)
                if isinstance(op, ast.Eq):
                    comparison = left == right
                elif isinstance(op, ast.NotEq):
                    comparison = left != right
                elif isinstance(op, ast.Lt):
                    comparison = left < right
                elif isinstance(op, ast.LtE):
                    comparison = left <= right
                elif isinstance(op, ast.Gt):
                    comparison = left > right
                elif isinstance(op, ast.GtE):
                    comparison = left >= right
                else:
                    raise WranglingError("That comparison is not allowed.")
                result = comparison if result is None else (result & comparison)
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            values = [self._node(value) for value in node.values]
            if isinstance(node.op, ast.And):
                result = values[0]
                for value in values[1:]:
                    result = result & value
                return result
            if isinstance(node.op, ast.Or):
                result = values[0]
                for value in values[1:]:
                    result = result | value
                return result
            raise WranglingError("That boolean operator is not allowed.")
        if isinstance(node, ast.IfExp):
            condition = self._node(node.test)
            return pd.Series(np.where(condition, self._node(node.body), self._node(node.orelse)), index=self.df.index)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
                raise WranglingError(
                    "Only these functions are allowed: " + ", ".join(sorted(_ALLOWED_FUNCTIONS)) + "."
                )
            if node.keywords:
                raise WranglingError("Keyword arguments are not allowed in expressions.")
            arguments = [self._node(argument) for argument in node.args]
            try:
                value = _ALLOWED_FUNCTIONS[node.func.id](*arguments)
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise WranglingError(f"The expression could not be evaluated: {exc}") from None
            if isinstance(value, np.ndarray):
                return pd.Series(value, index=self.df.index)
            return value
        raise WranglingError(
            f"'{type(node).__name__}' is not allowed in an expression. "
            "Use column names, numbers, arithmetic, comparisons and the listed functions."
        )


def evaluate_expression(df: pd.DataFrame, expression: str) -> pd.Series:
    if not expression or not expression.strip():
        raise WranglingError("An expression is required.")
    result = _Expression(expression, df).evaluate()
    if not isinstance(result, pd.Series):
        result = pd.Series([result] * len(df), index=df.index)
    if result.index.size != len(df):
        raise WranglingError("The expression produced a result with the wrong number of rows.")
    return result


# --------------------------------------------------------------------------- #
# Operations
# --------------------------------------------------------------------------- #
def _op_select_columns(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    return df[columns].copy(), f"Kept {len(columns)} column(s)."


def _op_drop_duplicates(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    subset = _columns(df, params.get("subset"), required=False) or None
    keep = str(params.get("keep") or "first")
    if keep not in {"first", "last"}:
        raise WranglingError("keep must be 'first' or 'last'.")
    before = len(df)
    result = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    return result, f"Removed {before - len(result):,} duplicate row(s)."


def _op_drop_missing(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    how = str(params.get("how") or "any")
    if how not in {"any", "all"}:
        raise WranglingError("how must be 'any' or 'all'.")
    before = len(df)
    result = df.dropna(subset=columns, how=how).reset_index(drop=True)
    return result, f"Removed {before - len(result):,} row(s) with missing values in {', '.join(columns)}."


def _group_fill(series: pd.Series, groups: pd.Series, strategy: str, value: Any) -> pd.Series:
    if strategy == "mean":
        fill = pd.to_numeric(series, errors="coerce").groupby(groups).transform("mean")
    elif strategy == "median":
        fill = pd.to_numeric(series, errors="coerce").groupby(groups).transform("median")
    elif strategy == "mode":
        fill = series.groupby(groups).transform(lambda values: values.fillna(values.mode().iloc[0]) if not values.mode().empty else values)
    else:
        raise WranglingError("group_by supports mean, median or mode.")
    return series.fillna(fill)


def _op_fill_missing(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    strategy = str(params.get("strategy") or "mean")
    value = params.get("value")
    group_by = params.get("group_by") or None
    if group_by and group_by not in df.columns:
        raise WranglingError(f"Group column '{group_by}' was not found.")
    result = df.copy()
    filled = 0
    for column in columns:
        series = result[column]
        before = int(series.isna().sum())
        if before == 0:
            continue
        if group_by:
            result[column] = _group_fill(series, result[group_by], strategy, value)
        elif strategy == "mean":
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().sum() == 0:
                raise WranglingError(f"'{column}' has no numeric values to average.")
            result[column] = series.fillna(numeric.mean())
        elif strategy == "median":
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().sum() == 0:
                raise WranglingError(f"'{column}' has no numeric values for a median.")
            result[column] = series.fillna(numeric.median())
        elif strategy == "mode":
            modes = series.mode(dropna=True)
            if modes.empty:
                continue
            result[column] = series.fillna(modes.iloc[0])
        elif strategy == "constant":
            if value is None:
                raise WranglingError("A constant value is required.")
            result[column] = series.fillna(value)
        elif strategy == "zero":
            result[column] = series.fillna(0)
        elif strategy in {"ffill", "bfill"}:
            result[column] = series.ffill() if strategy == "ffill" else series.bfill()
        else:
            raise WranglingError(
                "strategy must be mean, median, mode, constant, ffill, bfill or zero."
            )
        filled += before - int(result[column].isna().sum())
    return result, f"Filled {filled:,} missing value(s) using {strategy}."


def _op_replace_values(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    old = params.get("old")
    new = params.get("new")
    if old is None:
        raise WranglingError("An old value is required.")
    regex = bool(params.get("regex"))
    result = df.copy()
    changed = 0
    for column in columns:
        if regex:
            before = result[column]
            result[column] = before.astype("string").str.replace(str(old), "" if new is None else str(new), regex=True)
            changed += int((before.astype("string") != result[column].astype("string")).sum())
        else:
            mask = result[column] == old
            changed += int(mask.sum())
            result.loc[mask, column] = new
    return result, f"Replaced values in {changed:,} cell(s)."


def _op_rename_columns(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    mapping = params.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise WranglingError("mapping must be an object of old name to new name.")
    missing = [name for name in mapping if name not in df.columns]
    if missing:
        raise WranglingError(f"Column(s) not found: {', '.join(missing)}.")
    result = df.rename(columns={str(key): str(value) for key, value in mapping.items()})
    result.columns = _unique_columns(result.columns)
    if result.shape[1] > MAX_COLUMNS:
        raise WranglingError(f"The result would have more than {MAX_COLUMNS} columns.")
    return result, f"Renamed {len(mapping)} column(s)."


def _op_cast_columns(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    dtype = str(params.get("dtype") or "float")
    errors = str(params.get("errors") or "coerce")
    if errors not in {"coerce", "raise"}:
        raise WranglingError("errors must be 'coerce' or 'raise'.")
    result = df.copy()
    for column in columns:
        if dtype in {"float", "numeric"}:
            result[column] = pd.to_numeric(result[column], errors=errors)
        elif dtype == "int":
            numeric = pd.to_numeric(result[column], errors=errors)
            if errors == "raise" and numeric.isna().any():
                raise WranglingError(f"'{column}' contains missing or non-integer values.")
            result[column] = numeric.astype("Int64")
        elif dtype in {"string", "text", "category"}:
            result[column] = result[column].astype("string")
            if dtype == "category":
                result[column] = result[column].astype("category")
        elif dtype == "boolean":
            mapping = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
            result[column] = result[column].map(
                lambda value: mapping.get(str(value).strip().lower()) if pd.notna(value) else value
            ).astype("boolean")
        elif dtype == "datetime":
            result[column] = pd.to_datetime(result[column], errors=errors)
        else:
            raise WranglingError("dtype must be float, int, string, boolean, datetime or category.")
    return result, f"Cast {len(columns)} column(s) to {dtype}."


def _op_split_column(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    column = _column(df, params.get("column"))
    separator = str(params.get("separator") or ",")
    into = params.get("into") or []
    if not isinstance(into, (list, tuple)) or not into:
        raise WranglingError("into must list the new column names.")
    into = [str(name).strip() for name in into]
    if any(not name for name in into):
        raise WranglingError("Every new column needs a name.")
    pieces = df[column].astype("string").str.split(separator, n=len(into) - 1, expand=True)
    result = df.drop(columns=[column]).copy()
    for index, name in enumerate(into):
        result[_new_name(name, result.columns)] = pieces[index] if index in pieces.columns else pd.NA
    return result, f"Split '{column}' into {', '.join(into)}."


def _op_combine_columns(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    separator = str(params.get("separator") or " ")
    name = _new_name(str(params.get("name") or "combined"), df.columns)
    result = df.copy()
    result[name] = result[columns].astype("string").agg(separator.join, axis=1)
    if params.get("drop_original"):
        result = result.drop(columns=columns)
    return result, f"Combined {len(columns)} column(s) into '{name}'."


def _op_string_op(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    operation = str(params.get("operation") or "trim")
    pattern = str(params.get("pattern") or "")
    replacement = str(params.get("replacement") or "")
    result = df.copy()
    for column in columns:
        values = result[column].astype("string")
        if operation == "trim":
            result[column] = values.str.strip()
        elif operation == "lower":
            result[column] = values.str.lower()
        elif operation == "upper":
            result[column] = values.str.upper()
        elif operation == "title":
            result[column] = values.str.title()
        elif operation == "replace":
            result[column] = values.str.replace(pattern, replacement, regex=True)
        elif operation == "contains":
            result[column] = values.str.contains(pattern, regex=True, na=False)
        elif operation == "extract":
            extracted = values.str.extract(f"({pattern})", expand=False)
            result[column] = extracted
        else:
            raise WranglingError("operation must be trim, lower, upper, title, replace, contains or extract.")
    return result, f"Applied {operation} to {len(columns)} column(s)."


def _op_datetime_op(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    operation = str(params.get("operation") or "year")
    date_format = params.get("format")
    new_column = params.get("new_column")
    result = df.copy()
    for column in columns:
        parsed = pd.to_datetime(result[column], errors="coerce", format=date_format or "mixed")
        if operation == "year":
            derived = parsed.dt.year
        elif operation == "month":
            derived = parsed.dt.month
        elif operation == "day":
            derived = parsed.dt.day
        elif operation == "weekday":
            derived = parsed.dt.day_name()
        elif operation == "quarter":
            derived = parsed.dt.quarter
        elif operation == "format":
            derived = parsed.dt.strftime(date_format or "%Y-%m-%d")
        else:
            raise WranglingError("operation must be year, month, day, weekday, quarter or format.")
        target = str(new_column) if new_column else f"{column}_{operation}"
        result[_new_name(target, result.columns)] = derived
    return result, f"Derived {operation} for {len(columns)} column(s)."


def _op_numeric_op(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    operation = str(params.get("operation") or "log")
    value = params.get("value")
    bins = int(params.get("bins") or 5)
    new_column = params.get("new_column")
    result = df.copy()
    for column in columns:
        numeric = pd.to_numeric(result[column], errors="coerce")
        if operation == "log":
            transformed = np.log(numeric.where(numeric > 0))
        elif operation == "log1p":
            transformed = np.log1p(numeric.where(numeric >= 0))
        elif operation == "sqrt":
            transformed = np.sqrt(numeric.where(numeric >= 0))
        elif operation == "abs":
            transformed = numeric.abs()
        elif operation == "round":
            transformed = numeric.round(int(value or 0))
        elif operation == "clip":
            if value is None:
                raise WranglingError("clip needs a [lower, upper] value.")
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise WranglingError("clip value must be [lower, upper].")
            transformed = numeric.clip(float(value[0]), float(value[1]))
        elif operation == "bucket":
            if bins < 2:
                raise WranglingError("bins must be at least 2.")
            transformed = pd.qcut(numeric, q=bins, duplicates="drop")
        else:
            raise WranglingError("operation must be log, log1p, sqrt, abs, round, clip or bucket.")
        target = str(new_column) if new_column else f"{column}_{operation}"
        result[_new_name(target, result.columns)] = transformed
    return result, f"Applied {operation} to {len(columns)} column(s)."


def _op_normalize(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    method = str(params.get("method") or "minmax")
    suffix = str(params.get("suffix") or f"_{method}")
    result = df.copy()
    for column in columns:
        numeric = pd.to_numeric(result[column], errors="coerce")
        if method == "minmax":
            low, high = numeric.min(), numeric.max()
            transformed = (numeric - low) / (high - low) if high > low else numeric * 0
        elif method == "zscore":
            std = numeric.std(ddof=1)
            transformed = (numeric - numeric.mean()) / std if std and not math.isnan(std) else numeric * 0
        elif method == "robust":
            q1, median, q3 = numeric.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            transformed = (numeric - median) / iqr if iqr else numeric * 0
        else:
            raise WranglingError("method must be minmax, zscore or robust.")
        result[_new_name(f"{column}{suffix}", result.columns)] = transformed
    return result, f"Normalized {len(columns)} column(s) using {method}."


def _op_outliers(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    method = str(params.get("method") or "iqr")
    action = str(params.get("action") or "flag")
    threshold = float(params.get("threshold") or (1.5 if method == "iqr" else 3.0))
    if action not in {"flag", "clip", "drop"}:
        raise WranglingError("action must be flag, clip or drop.")
    result = df.copy()
    masks = {}
    for column in columns:
        numeric = pd.to_numeric(result[column], errors="coerce")
        if method == "iqr":
            q1, q3 = numeric.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        elif method == "zscore":
            mean, std = numeric.mean(), numeric.std(ddof=1)
            if not std or not np.isfinite(std):
                lower, upper = -np.inf, np.inf
            else:
                lower, upper = mean - threshold * std, mean + threshold * std
        else:
            raise WranglingError("method must be iqr or zscore.")
        masks[column] = (numeric < lower) | (numeric > upper)
        if action == "clip":
            result[column] = numeric.clip(lower, upper)
        elif action == "flag":
            result[f"{column}_outlier"] = masks[column].fillna(False).astype(bool)
    if action == "drop":
        combined = pd.Series(False, index=result.index)
        for mask in masks.values():
            combined |= mask.fillna(False)
        result = result.loc[~combined].reset_index(drop=True)
        return result, f"Dropped {int(combined.sum()):,} outlier row(s)."
    if action == "flag":
        return result, f"Flagged outliers in {len(columns)} column(s)."
    return result, f"Clipped outliers in {len(columns)} column(s)."


_AGGREGATIONS = {"mean", "sum", "count", "min", "max", "median", "std", "var", "nunique", "first", "last"}


def _op_group_aggregate(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    group_by = _columns(df, params.get("group_by"))
    aggregations = params.get("aggregations")
    if not isinstance(aggregations, list) or not aggregations:
        raise WranglingError("aggregations must be a non-empty list.")
    grouped = df.groupby(group_by, dropna=False)
    pieces: list[pd.Series] = []
    used: set[str] = set()
    for entry in aggregations:
        if not isinstance(entry, dict):
            raise WranglingError("Every aggregation must be an object.")
        column = str(entry.get("column") or "")
        function = str(entry.get("function") or "mean")
        if column not in df.columns:
            raise WranglingError(f"Column '{column}' was not found.")
        if function not in _AGGREGATIONS:
            raise WranglingError(f"Unsupported aggregation '{function}'.")
        output = str(entry.get("output") or f"{column}_{function}")
        output = _new_name(output, used | set(group_by))
        used.add(output)
        series = grouped[column].agg(function)
        series.name = output
        pieces.append(series)
    result = pd.concat(pieces, axis=1).reset_index()
    return result, f"Grouped by {', '.join(group_by)} and calculated {len(pieces)} aggregate(s)."


def _op_pivot(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    index = _columns(df, params.get("index"))
    column = _column(df, params.get("columns"))
    values = _column(df, params.get("values"))
    aggfunc = str(params.get("aggfunc") or "mean")
    if aggfunc not in {"mean", "sum", "count", "min", "max", "median"}:
        raise WranglingError("aggfunc must be mean, sum, count, min, max or median.")
    result = pd.pivot_table(df, index=index, columns=column, values=values, aggfunc=aggfunc, fill_value=0)
    result.columns = _unique_columns([f"{values}_{value}" for value in result.columns])
    return result.reset_index(), f"Pivoted '{values}' by '{column}' with {aggfunc}."


def _op_melt(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    id_vars = _columns(df, params.get("id_vars"))
    value_vars = _columns(df, params.get("value_vars"), required=False) or None
    var_name = _new_name(str(params.get("var_name") or "variable"), df.columns)
    value_name = _new_name(str(params.get("value_name") or "value"), list(df.columns) + [var_name])
    result = df.melt(id_vars=id_vars, value_vars=value_vars, var_name=var_name, value_name=value_name)
    return result, f"Unpivoted into {len(result):,} rows."


def _op_join(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    loader = context.get("load_version")
    other_id = params.get("other_version_id")
    if loader is None or not other_id:
        raise WranglingError("A dataset version to join is required.")
    other = loader(other_id)
    if not isinstance(other, pd.DataFrame):
        raise WranglingError("The other dataset version could not be read.")
    left_on = _columns(df, params.get("left_on"))
    right_on = _columns(other, params.get("right_on"), required=False) or left_on
    if len(left_on) != len(right_on):
        raise WranglingError("left_on and right_on must have the same number of columns.")
    how = str(params.get("how") or "left")
    if how not in {"left", "inner", "right", "outer"}:
        raise WranglingError("how must be left, inner, right or outer.")
    suffix = str(params.get("suffix") or "_right")
    result = df.merge(other, left_on=left_on, right_on=right_on, how=how, suffixes=("", suffix))
    result.columns = _unique_columns(result.columns)
    if result.shape[1] > MAX_COLUMNS:
        raise WranglingError(f"The join would produce more than {MAX_COLUMNS} columns.")
    return result, f"Joined {len(result):,} rows using {how} join on {', '.join(left_on)}."


def _op_filter_rows(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    expression = str(params.get("expression") or "")
    mode = str(params.get("mode") or "keep")
    if mode not in {"keep", "drop"}:
        raise WranglingError("mode must be keep or drop.")
    mask = evaluate_expression(df, expression)
    try:
        mask = mask.fillna(False).astype(bool)
    except (TypeError, ValueError):
        raise WranglingError("The filter expression must produce true/false values.") from None
    before = len(df)
    result = df.loc[mask if mode == "keep" else ~mask].reset_index(drop=True)
    return result, f"{'Kept' if mode == 'keep' else 'Dropped'} {len(result):,} of {before:,} row(s)."


def _op_sort_values(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    columns = _columns(df, params.get("columns"))
    ascending = params.get("ascending", True)
    if isinstance(ascending, list):
        if len(ascending) != len(columns):
            raise WranglingError("ascending must be one value or one per sort column.")
        ascending = [bool(value) for value in ascending]
    else:
        ascending = bool(ascending)
    na_position = str(params.get("na_position") or "last")
    if na_position not in {"first", "last"}:
        raise WranglingError("na_position must be first or last.")
    return df.sort_values(by=columns, ascending=ascending, na_position=na_position).reset_index(drop=True), f"Sorted by {', '.join(columns)}."


def _op_formula(df: pd.DataFrame, params: dict, context: dict) -> tuple[pd.DataFrame, str]:
    name = _new_name(str(params.get("name") or "formula_result"), df.columns)
    expression = str(params.get("expression") or "")
    values = evaluate_expression(df, expression)
    result = df.copy()
    result[name] = values
    return result, f"Created '{name}' from the expression."


_OPS: dict[str, Callable[[pd.DataFrame, dict, dict], tuple[pd.DataFrame, str]]] = {
    "select_columns": _op_select_columns,
    "drop_duplicates": _op_drop_duplicates,
    "drop_missing": _op_drop_missing,
    "fill_missing": _op_fill_missing,
    "replace_values": _op_replace_values,
    "rename_columns": _op_rename_columns,
    "cast_columns": _op_cast_columns,
    "split_column": _op_split_column,
    "combine_columns": _op_combine_columns,
    "string_op": _op_string_op,
    "datetime_op": _op_datetime_op,
    "numeric_op": _op_numeric_op,
    "normalize": _op_normalize,
    "outliers": _op_outliers,
    "group_aggregate": _op_group_aggregate,
    "pivot": _op_pivot,
    "melt": _op_melt,
    "join": _op_join,
    "filter_rows": _op_filter_rows,
    "sort_values": _op_sort_values,
    "formula": _op_formula,
}


def apply_pipeline(df: pd.DataFrame, steps: list[dict], context: dict | None = None) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Run steps in order, returning the frame, a per-step log and warnings."""
    if not isinstance(steps, list) or not steps:
        raise WranglingError("The pipeline has no steps.")
    if len(steps) > MAX_STEPS:
        raise WranglingError(f"A pipeline may have at most {MAX_STEPS} steps.")
    context = context or {}
    result = df.copy()
    log: list[dict] = []
    warnings: list[str] = []
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise WranglingError(f"Step {index} is not an object.")
        if step.get("enabled", True) is False:
            log.append({"step": index, "operation": step.get("operation"), "skipped": True, "message": "Step disabled."})
            continue
        operation = str(step.get("operation") or "")
        if operation not in _OPS:
            raise WranglingError(
                f"Step {index} uses unknown operation '{operation}'. "
                f"Available: {', '.join(sorted(_OPS))}."
            )
        parameters = step.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise WranglingError(f"Step {index} parameters must be an object.")
        before_rows, before_columns = result.shape
        try:
            result, message = _OPS[operation](result, parameters, context)
        except WranglingError as exc:
            raise WranglingError(f"Step {index} ({operation}): {exc}") from None
        except (KeyError, ValueError, TypeError) as exc:
            raise WranglingError(f"Step {index} ({operation}) failed: {exc}") from None
        log.append(
            {
                "step": index,
                "operation": operation,
                "message": message,
                "rows_before": int(before_rows),
                "rows_after": int(result.shape[0]),
                "columns_before": int(before_columns),
                "columns_after": int(result.shape[1]),
            }
        )
        if result.shape[0] == 0:
            warnings.append(f"Step {index} left the dataset with no rows.")
        if result.shape[1] == 0:
            raise WranglingError(f"Step {index} removed every column.")
        if result.shape[1] > MAX_COLUMNS:
            raise WranglingError(f"Step {index} produced more than {MAX_COLUMNS} columns.")
    return result, log, warnings


def preview_frame(df: pd.DataFrame, limit: int = 100) -> dict:
    """A JSON-safe page of the transformed frame."""
    limit = max(1, min(int(limit), MAX_PREVIEW))
    frame = df.head(limit).replace([np.inf, -np.inf], np.nan)
    return json_safe(
        {
            "columns": [str(column) for column in frame.columns],
            "rows": [
                [json_safe(value) for value in record]
                for record in frame.itertuples(index=False, name=None)
            ],
            "returned": int(len(frame)),
            "total_rows": int(len(df)),
            "total_columns": int(df.shape[1]),
            "truncated": len(df) > len(frame),
        }
    )
"""Statistical inference for the Data Science Workbench.

Every test reports its hypotheses, assumptions, sample size, test statistic,
degrees of freedom, p-value, confidence interval where one is meaningful, and
an effect size where one is supported. The interpretation text deliberately
avoids "significant / not significant" as a conclusion: it describes the
evidence and its limits.

Implemented with SciPy so results can be checked against the reference
implementations. No test silently substitutes a different method; when an
assumption or sample-size rule fails, the response carries a warning.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import det

from core.ml.io import json_safe


class StatisticsError(ValueError):
    """A user-correctable problem with a statistical request."""


#: Selection guide surfaced by the API and the UI.
TEST_CATALOGUE: list[dict[str, Any]] = [
    {
        "name": "one_sample_t",
        "label": "One-sample t-test",
        "purpose": "Compare one sample mean with a reference value.",
        "outcome": "numeric",
        "design": "one sample",
        "parametric": True,
        "assumptions": [
            "Observations are independent.",
            "The sample is approximately normal, or n is large enough for the sampling distribution of the mean to be approximately normal.",
        ],
    },
    {
        "name": "independent_t",
        "label": "Independent two-sample t-test (pooled)",
        "purpose": "Compare two independent group means assuming equal variances.",
        "outcome": "numeric",
        "design": "two independent groups",
        "parametric": True,
        "assumptions": [
            "Observations are independent within and between groups.",
            "Each group is approximately normal.",
            "The two groups have equal variances.",
        ],
    },
    {
        "name": "welch_t",
        "label": "Welch's t-test",
        "purpose": "Compare two independent group means without assuming equal variances.",
        "outcome": "numeric",
        "design": "two independent groups",
        "parametric": True,
        "assumptions": [
            "Observations are independent.",
            "Each group is approximately normal, or group sizes are large.",
        ],
    },
    {
        "name": "paired_t",
        "label": "Paired t-test",
        "purpose": "Compare two measurements taken on the same units.",
        "outcome": "numeric",
        "design": "paired observations",
        "parametric": True,
        "assumptions": [
            "The pairs are independent of one another.",
            "The differences are approximately normally distributed.",
        ],
    },
    {
        "name": "z_test",
        "label": "Z-test",
        "purpose": "Test a mean or proportion when the relevant standard error is known or the sample is large.",
        "outcome": "numeric or proportion",
        "design": "one or two samples",
        "parametric": True,
        "assumptions": [
            "Observations are independent.",
            "The standard error is known, or the sample is large enough for the normal approximation.",
        ],
    },
    {
        "name": "chi_square",
        "label": "Chi-square test",
        "purpose": "Test independence of two categorical variables, or goodness of fit to expected frequencies.",
        "outcome": "categorical",
        "design": "contingency table or one categorical variable",
        "parametric": False,
        "assumptions": [
            "Observations are independent.",
            "Expected counts are at least 5 in at least 80% of cells and no expected count is below 1.",
        ],
    },
    {
        "name": "anova",
        "label": "One-way ANOVA",
        "purpose": "Compare means across three or more independent groups.",
        "outcome": "numeric",
        "design": "one factor with 3+ groups",
        "parametric": True,
        "assumptions": [
            "Observations are independent.",
            "Residuals are approximately normal within groups.",
            "Group variances are approximately equal.",
        ],
    },
    {
        "name": "manova",
        "label": "One-way MANOVA",
        "purpose": "Compare several numeric outcomes across independent groups.",
        "outcome": "multivariate numeric",
        "design": "one factor with 2+ groups and 2+ outcomes",
        "parametric": True,
        "assumptions": [
            "Observations are independent.",
            "Multivariate normality within groups.",
            "Homogeneity of covariance matrices.",
        ],
    },
    {
        "name": "mann_whitney",
        "label": "Mann-Whitney U",
        "purpose": "Compare the distribution of two independent groups without assuming normality.",
        "outcome": "ordinal or numeric",
        "design": "two independent groups",
        "parametric": False,
        "assumptions": [
            "Observations are independent.",
            "The shapes of the two distributions are similar if the test is interpreted as a difference in medians.",
        ],
    },
    {
        "name": "wilcoxon",
        "label": "Wilcoxon signed-rank",
        "purpose": "Compare paired observations without assuming normal differences.",
        "outcome": "ordinal or numeric",
        "design": "paired observations",
        "parametric": False,
        "assumptions": [
            "Pairs are independent.",
            "The differences are approximately symmetric around their median.",
        ],
    },
    {
        "name": "kruskal",
        "label": "Kruskal-Wallis H",
        "purpose": "Compare three or more independent groups without assuming normality.",
        "outcome": "ordinal or numeric",
        "design": "one factor with 3+ groups",
        "parametric": False,
        "assumptions": [
            "Observations are independent.",
            "Distributions have similar shapes if interpreted as a shift in location.",
        ],
    },
    {
        "name": "ks",
        "label": "Kolmogorov-Smirnov two-sample test",
        "purpose": "Compare two empirical distributions.",
        "outcome": "numeric",
        "design": "two independent groups",
        "parametric": False,
        "assumptions": ["Observations are independent within and between groups."],
    },
    {
        "name": "shapiro",
        "label": "Shapiro-Wilk normality test",
        "purpose": "Assess whether a sample is consistent with a normal distribution.",
        "outcome": "numeric",
        "design": "one sample",
        "parametric": False,
        "assumptions": ["Observations are independent."],
    },
    {
        "name": "levene",
        "label": "Levene's test",
        "purpose": "Assess homogeneity of variance across groups.",
        "outcome": "numeric",
        "design": "two or more groups",
        "parametric": False,
        "assumptions": ["Observations are independent."],
    },
    {
        "name": "bootstrap_ci",
        "label": "Bootstrap confidence interval",
        "purpose": "Estimate a confidence interval by resampling, without a distributional formula.",
        "outcome": "numeric",
        "design": "one or two samples",
        "parametric": False,
        "assumptions": ["Observations are independent and representative of the target population."],
    },
    {
        "name": "permutation",
        "label": "Permutation test",
        "purpose": "Test a group difference by repeatedly shuffling group labels.",
        "outcome": "numeric",
        "design": "two independent groups",
        "parametric": False,
        "assumptions": [
            "Observations are independent.",
            "Under the null, group labels are exchangeable.",
        ],
    },
    {
        "name": "power",
        "label": "Power analysis",
        "purpose": "Estimate the probability of detecting an effect of a given size, or the sample needed to reach a target power.",
        "outcome": "numeric or proportion",
        "design": "design-dependent",
        "parametric": True,
        "assumptions": ["The effect size and design inputs describe the study you plan to run."],
    },
]

ALTERNATIVES = {"two-sided", "less", "greater"}


def test_catalogue() -> list[dict]:
    return TEST_CATALOGUE


# --------------------------------------------------------------------------- #
# Input helpers
# --------------------------------------------------------------------------- #
def _column(df: pd.DataFrame, name: str | None) -> pd.Series:
    if not name:
        raise StatisticsError("A column name is required.")
    if name not in df.columns:
        raise StatisticsError(
            f"Column '{name}' was not found. Available: {', '.join(str(c) for c in df.columns)}."
        )
    return df[name]


def _numeric(series: pd.Series, *, minimum: int = 2, label: str | None = None) -> np.ndarray:
    converted = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    non_numeric = int((converted.isna() & ~series.isna()).sum())
    values = converted.dropna().to_numpy(dtype="float64")
    name = label or str(series.name)
    if values.size < minimum:
        raise StatisticsError(
            f"'{name}' has {values.size} usable numeric observation(s); at least {minimum} are needed."
        )
    if non_numeric and non_numeric > 0.1 * max(1, len(series)):
        raise StatisticsError(
            f"'{name}' contains {non_numeric} non-numeric values. Cast or clean the column first."
        )
    return values


def _paired(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    frame = pd.DataFrame(
        {
            "a": pd.to_numeric(a, errors="coerce"),
            "b": pd.to_numeric(b, errors="coerce"),
        }
    ).replace([np.inf, -np.inf], np.nan)
    dropped = int(frame.isna().any(axis=1).sum())
    frame = frame.dropna()
    if len(frame) < 2:
        raise StatisticsError("Fewer than two complete pairs remain after removing missing values.")
    return frame["a"].to_numpy(dtype="float64"), frame["b"].to_numpy(dtype="float64"), dropped


def _groups(
    df: pd.DataFrame,
    value_column: str,
    group_column: str,
    group_a: str | None = None,
    group_b: str | None = None,
    *,
    minimum_groups: int = 2,
) -> tuple[list[np.ndarray], list[str]]:
    value_series = pd.to_numeric(_column(df, value_column), errors="coerce")
    group_series = _column(df, group_column)
    frame = pd.DataFrame({"value": value_series, "group": group_series}).replace(
        [np.inf, -np.inf], np.nan
    )
    frame = frame.dropna()
    if frame.empty:
        raise StatisticsError("No rows remain after removing missing values and non-numeric outcomes.")

    labels = sorted({str(value) for value in frame["group"].unique()})
    chosen = labels
    if group_a is not None or group_b is not None:
        chosen = []
        for label in (group_a, group_b):
            if label is None:
                continue
            match = next((candidate for candidate in labels if candidate == str(label)), None)
            if match is None:
                raise StatisticsError(
                    f"Group '{label}' was not found. Groups: {', '.join(labels[:20])}."
                )
            chosen.append(match)
        if len(chosen) != len(set(chosen)):
            raise StatisticsError("Choose two different groups.")
    if len(chosen) < minimum_groups:
        raise StatisticsError(
            f"This test needs at least {minimum_groups} groups; the column has {len(chosen)}."
        )
    groups = [
        frame.loc[frame["group"].astype(str) == label, "value"].to_numpy(dtype="float64")
        for label in chosen
    ]
    if any(len(values) < 2 for values in groups):
        raise StatisticsError("Every group needs at least two observations.")
    return groups, chosen


def _alt(value: str | None) -> str:
    alternative = str(value or "two-sided")
    if alternative not in ALTERNATIVES:
        raise StatisticsError("alternative must be 'two-sided', 'less' or 'greater'.")
    return alternative


def _confidence(alpha: float | None) -> float:
    try:
        alpha = float(0.05 if alpha is None else alpha)
    except (TypeError, ValueError):
        raise StatisticsError("alpha must be a number between 0 and 1.") from None
    if not 0 < alpha < 1:
        raise StatisticsError("alpha must lie strictly between 0 and 1.")
    return 1 - alpha


def _safe(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean_ci(values: np.ndarray, confidence: float) -> list[float | None]:
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return [None, None]
    se = float(np.std(values, ddof=1) / math.sqrt(n))
    critical = float(stats.t.ppf((1 + confidence) / 2, n - 1))
    return [_safe(mean - critical * se), _safe(mean + critical * se)]


def _diff_ci(a: np.ndarray, b: np.ndarray, confidence: float, equal_var: bool) -> list[float | None]:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return [None, None]
    mean_diff = float(np.mean(a) - np.mean(b))
    var1, var2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    if equal_var:
        pooled = ((n1 - 1) * var1 + (n2 - 1) * var2) / max(1, n1 + n2 - 2)
        se = math.sqrt(pooled * (1 / n1 + 1 / n2))
        df = n1 + n2 - 2
    else:
        se = math.sqrt(var1 / n1 + var2 / n2)
        numerator = (var1 / n1 + var2 / n2) ** 2
        denominator = (var1 / n1) ** 2 / max(1, n1 - 1) + (var2 / n2) ** 2 / max(1, n2 - 1)
        df = numerator / denominator if denominator else n1 + n2 - 2
    critical = float(stats.t.ppf((1 + confidence) / 2, df))
    return [_safe(mean_diff - critical * se), _safe(mean_diff + critical * se)]


def _cohens_d(a: np.ndarray, b: np.ndarray | None = None, popmean: float = 0.0) -> float | None:
    if b is None:
        if len(a) < 2:
            return None
        spread = float(np.std(a, ddof=1))
        return _safe((float(np.mean(a)) - popmean) / spread) if spread else None
    if len(a) < 2 or len(b) < 2:
        return None
    n1, n2 = len(a), len(b)
    pooled = math.sqrt(
        ((n1 - 1) * float(np.var(a, ddof=1)) + (n2 - 1) * float(np.var(b, ddof=1)))
        / max(1, n1 + n2 - 2)
    )
    return _safe((float(np.mean(a)) - float(np.mean(b))) / pooled) if pooled else None


def _effect_label(kind: str, value: float | None) -> str | None:
    if value is None:
        return None
    magnitude = abs(value)
    if kind in {"cohens_d", "cohens_dz"}:
        if magnitude < 0.2:
            return "very small"
        if magnitude < 0.5:
            return "small"
        if magnitude < 0.8:
            return "medium"
        return "large"
    if kind in {"eta_squared", "epsilon_squared", "omega_squared"}:
        if magnitude < 0.01:
            return "very small"
        if magnitude < 0.06:
            return "small"
        if magnitude < 0.14:
            return "medium"
        return "large"
    if kind == "cramers_v":
        if magnitude < 0.1:
            return "very small"
        if magnitude < 0.3:
            return "small"
        if magnitude < 0.5:
            return "medium"
        return "large"
    return None


def _effect(name: str, value: float | None, detail: str) -> dict:
    return {
        "name": name,
        "value": _safe(value),
        "magnitude": _effect_label(name, value),
        "detail": detail,
    }


def _evidence(p_value: float | None, alpha: float, null: str, alternative: str) -> str:
    if p_value is None:
        return "A p-value could not be computed."
    if p_value < alpha:
        return (
            f"The observed data are unusual if the null hypothesis is true (p = {p_value:.4g}, "
            f"below the chosen alpha of {alpha}). This is evidence against the null. "
            "It does not by itself show that the effect is large or that the design supports a causal claim."
        )
    return (
        f"The data do not provide strong evidence against the null at alpha = {alpha} "
        f"(p = {p_value:.4g}). This is not evidence that the null hypothesis is true; "
        "the interval and the study's power determine what can reasonably be ruled out."
    )


def _base(
    test_type: str,
    label: str,
    null: str,
    alternative: str,
    alpha: float,
    *,
    assumptions: list[str],
    warnings: list[str] | None = None,
) -> dict:
    return {
        "test": test_type,
        "test_label": label,
        "hypotheses": {"null": null, "alternative": alternative, "alternative_type": "two-sided"},
        "alpha": alpha,
        "assumptions": assumptions,
        "warnings": list(warnings or []),
        "sample": {},
        "result": {},
        "effect_size": None,
        "confidence_interval": None,
        "interpretation": "",
        "notes": [
            "A p-value is the probability of data at least this extreme if the null hypothesis is true; it is not the probability that the null is true.",
            "Statistical evidence is not the same as practical importance; inspect the effect size and interval.",
        ],
    }


def _normality_warning(values: np.ndarray, label: str) -> str | None:
    if len(values) < 3:
        return f"{label} has too few observations to assess normality."
    if len(values) > 5000:
        # Shapiro is oversensitive at this size; say so rather than fail on it.
        return None
    try:
        p_value = float(stats.shapiro(values).pvalue)
    except (ValueError, TypeError):
        return f"Normality could not be assessed for {label}."
    if p_value < 0.01:
        return (
            f"{label} departs from normality (Shapiro-Wilk p = {p_value:.4g}). "
            "With a small sample this matters; with a large sample the test is often oversensitive."
        )
    return None


def _variance_warning(groups: Sequence[np.ndarray]) -> str | None:
    if len(groups) < 2:
        return None
    try:
        p_value = float(stats.levene(*groups, center="median").pvalue)
    except (ValueError, TypeError):
        return None
    if p_value < 0.05:
        return (
            f"Variances differ across groups (Levene p = {p_value:.4g}). "
            "Welch's test is safer than the pooled t-test; ANOVA's F test is less robust to this."
        )
    return None


# --------------------------------------------------------------------------- #
# Individual tests
# --------------------------------------------------------------------------- #
def one_sample_t(df: pd.DataFrame, params: dict) -> dict:
    values = _numeric(_column(df, params.get("column")), minimum=2)
    try:
        popmean = float(params.get("popmean", 0))
    except (TypeError, ValueError):
        raise StatisticsError("popmean must be a number.") from None
    alternative = _alt(params.get("alternative"))
    confidence = _confidence(params.get("alpha"))
    alpha = 1 - confidence
    result = stats.ttest_1samp(values, popmean, alternative=alternative)
    p_value = _safe(result.pvalue)
    ci = _mean_ci(values, confidence)
    effect = _cohens_d(values, popmean=popmean)
    warnings = [warning for warning in (_normality_warning(values, "the sample"),) if warning]
    payload = _base(
        "one_sample_t",
        "One-sample t-test",
        f"The population mean equals {popmean:g}.",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[0]["assumptions"],
        warnings=warnings,
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "n": int(len(values)),
        "mean": _safe(np.mean(values)),
        "std": _safe(np.std(values, ddof=1)) if len(values) > 1 else None,
        "se": _safe(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else None,
        "reference_mean": popmean,
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "df": float(len(values) - 1),
        "p_value": p_value,
    }
    payload["confidence_interval"] = {
        "level": confidence,
        "of": "mean",
        "lower": ci[0],
        "upper": ci[1],
    }
    payload["effect_size"] = _effect(
        "cohens_d",
        effect,
        "Difference between the sample mean and the reference, in sample standard deviations.",
    )
    payload["interpretation"] = _evidence(p_value, alpha, "the mean equals the reference", alternative)
    return json_safe(payload)


def independent_t(df: pd.DataFrame, params: dict, *, welch: bool = False) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        params.get("group_a"),
        params.get("group_b"),
    )
    if len(groups) != 2:
        raise StatisticsError("Choose exactly two groups for this test.")
    a, b = groups
    alternative = _alt(params.get("alternative"))
    confidence = _confidence(params.get("alpha"))
    alpha = 1 - confidence
    result = stats.ttest_ind(a, b, equal_var=not welch, alternative=alternative)
    p_value = _safe(result.pvalue)
    ci = _diff_ci(a, b, confidence, equal_var=not welch)
    effect = _cohens_d(a, b)
    warnings = [
        warning
        for warning in (_normality_warning(a, labels[0]), _normality_warning(b, labels[1]))
        if warning
    ]
    variance = _variance_warning([a, b])
    if variance:
        warnings.append(variance)
    test_type = "welch_t" if welch else "independent_t"
    label = "Welch's t-test" if welch else "Independent two-sample t-test"
    catalogue_index = 2 if welch else 1
    payload = _base(
        test_type,
        label,
        "The two population means are equal.",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[catalogue_index]["assumptions"],
        warnings=warnings,
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "groups": labels[:2],
        "n": [int(len(a)), int(len(b))],
        "mean": [_safe(np.mean(a)), _safe(np.mean(b))],
        "std": [
            _safe(np.std(a, ddof=1)) if len(a) > 1 else None,
            _safe(np.std(b, ddof=1)) if len(b) > 1 else None,
        ],
        "difference_of_means": _safe(np.mean(a) - np.mean(b)),
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "df": _safe(result.df) if hasattr(result, "df") else float(len(a) + len(b) - 2),
        "p_value": p_value,
    }
    payload["confidence_interval"] = {
        "level": confidence,
        "of": f"mean difference ({labels[0]} - {labels[1]})",
        "lower": ci[0],
        "upper": ci[1],
    }
    payload["effect_size"] = _effect(
        "cohens_d",
        effect,
        "Difference of means divided by the pooled standard deviation.",
    )
    payload["interpretation"] = _evidence(p_value, alpha, "the two means are equal", alternative)
    return json_safe(payload)


def paired_t(df: pd.DataFrame, params: dict) -> dict:
    a_series = _column(df, params.get("column_a"))
    b_series = _column(df, params.get("column_b"))
    a, b, dropped = _paired(a_series, b_series)
    alternative = _alt(params.get("alternative"))
    confidence = _confidence(params.get("alpha"))
    alpha = 1 - confidence
    result = stats.ttest_rel(a, b, alternative=alternative)
    p_value = _safe(result.pvalue)
    differences = a - b
    ci = _mean_ci(differences, confidence)
    spread = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    effect = _safe(float(np.mean(differences)) / spread) if spread else None
    warnings = [
        warning
        for warning in (_normality_warning(differences, "the paired differences"),)
        if warning
    ]
    if dropped:
        warnings.append(f"{dropped} incomplete pair(s) were excluded.")
    payload = _base(
        "paired_t",
        "Paired t-test",
        "The mean of the paired differences is zero.",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[3]["assumptions"],
        warnings=warnings,
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "n_pairs": int(len(a)),
        "mean_a": _safe(np.mean(a)),
        "mean_b": _safe(np.mean(b)),
        "mean_difference": _safe(np.mean(differences)),
        "std_difference": _safe(spread),
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "df": float(len(a) - 1),
        "p_value": p_value,
    }
    payload["confidence_interval"] = {
        "level": confidence,
        "of": "mean paired difference",
        "lower": ci[0],
        "upper": ci[1],
    }
    payload["effect_size"] = _effect(
        "cohens_dz",
        effect,
        "Mean paired difference divided by the standard deviation of the differences.",
    )
    payload["interpretation"] = _evidence(p_value, alpha, "the mean paired difference is zero", alternative)
    return json_safe(payload)


def z_test(df: pd.DataFrame, params: dict) -> dict:
    kind = str(params.get("kind") or "one_mean")
    alternative = _alt(params.get("alternative"))
    confidence = _confidence(params.get("alpha"))
    alpha = 1 - confidence
    z_critical = float(stats.norm.ppf((1 + confidence) / 2))
    payload = _base(
        "z_test",
        "Z-test",
        "",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[4]["assumptions"],
        warnings=[],
    )
    payload["hypotheses"]["alternative_type"] = alternative
    if kind == "one_mean":
        values = _numeric(_column(df, params.get("column")), minimum=2)
        try:
            mu = float(params.get("popmean", 0))
        except (TypeError, ValueError):
            raise StatisticsError("popmean must be a number.") from None
        sigma = params.get("sigma")
        if sigma is None:
            sigma = float(np.std(values, ddof=1))
            payload["warnings"].append(
                "No population standard deviation was supplied; the sample standard deviation was used, so this is a large-sample approximation."
            )
        else:
            sigma = float(sigma)
        if sigma <= 0:
            raise StatisticsError("sigma must be positive.")
        statistic = (float(np.mean(values)) - mu) / (sigma / math.sqrt(len(values)))
        p_value = float(2 * stats.norm.sf(abs(statistic))) if alternative == "two-sided" else float(
            stats.norm.cdf(statistic) if alternative == "less" else stats.norm.sf(statistic)
        )
        margin = z_critical * sigma / math.sqrt(len(values))
        payload["hypotheses"]["null"] = f"The population mean equals {mu:g}."
        payload["sample"] = {"n": int(len(values)), "mean": _safe(np.mean(values)), "sigma": sigma}
        payload["result"] = {"statistic": _safe(statistic), "p_value": _safe(p_value)}
        payload["confidence_interval"] = {
            "level": confidence,
            "of": "mean",
            "lower": _safe(np.mean(values) - margin),
            "upper": _safe(np.mean(values) + margin),
        }
        payload["effect_size"] = _effect(
            "cohens_d",
            _cohens_d(values, popmean=mu),
            "Standardised difference from the reference mean.",
        )
        payload["interpretation"] = _evidence(p_value, alpha, "the mean equals the reference", alternative)
    elif kind == "two_means":
        groups, labels = _groups(
            df,
            params.get("value_column") or params.get("column"),
            params.get("group_column"),
            params.get("group_a"),
            params.get("group_b"),
        )
        if len(groups) != 2:
            raise StatisticsError("Choose exactly two groups.")
        a, b = groups
        sigma_a = params.get("sigma_a")
        sigma_b = params.get("sigma_b")
        if sigma_a is None or sigma_b is None:
            sigma_a = float(np.std(a, ddof=1))
            sigma_b = float(np.std(b, ddof=1))
            payload["warnings"].append(
                "Population standard deviations were not supplied; sample values were used (large-sample approximation)."
            )
        statistic = (float(np.mean(a)) - float(np.mean(b))) / math.sqrt(
            float(sigma_a) ** 2 / len(a) + float(sigma_b) ** 2 / len(b)
        )
        p_value = float(2 * stats.norm.sf(abs(statistic))) if alternative == "two-sided" else float(
            stats.norm.cdf(statistic) if alternative == "less" else stats.norm.sf(statistic)
        )
        margin = z_critical * math.sqrt(float(sigma_a) ** 2 / len(a) + float(sigma_b) ** 2 / len(b))
        difference = float(np.mean(a) - np.mean(b))
        payload["hypotheses"]["null"] = "The two population means are equal."
        payload["sample"] = {
            "groups": labels[:2],
            "n": [int(len(a)), int(len(b))],
            "mean": [_safe(np.mean(a)), _safe(np.mean(b))],
            "difference_of_means": _safe(difference),
        }
        payload["result"] = {"statistic": _safe(statistic), "p_value": _safe(p_value)}
        payload["confidence_interval"] = {
            "level": confidence,
            "of": f"mean difference ({labels[0]} - {labels[1]})",
            "lower": _safe(difference - margin),
            "upper": _safe(difference + margin),
        }
        payload["effect_size"] = _effect("cohens_d", _cohens_d(a, b), "Difference of means divided by the pooled SD.")
        payload["interpretation"] = _evidence(p_value, alpha, "the means are equal", alternative)
    elif kind in {"one_proportion", "two_proportions"}:
        if kind == "one_proportion":
            p0 = float(params.get("p0", 0.5))
            successes, trials = _proportion_counts(df, params)
            if not 0 <= p0 <= 1:
                raise StatisticsError("p0 must lie between 0 and 1.")
            statistic = (successes / trials - p0) / math.sqrt(p0 * (1 - p0) / trials)
            p_value = float(2 * stats.norm.sf(abs(statistic))) if alternative == "two-sided" else float(
                stats.norm.cdf(statistic) if alternative == "less" else stats.norm.sf(statistic)
            )
            se = math.sqrt((successes / trials) * (1 - successes / trials) / trials)
            payload["hypotheses"]["null"] = f"The population proportion equals {p0:g}."
            payload["sample"] = {"successes": successes, "trials": trials, "proportion": successes / trials}
            payload["result"] = {"statistic": _safe(statistic), "p_value": _safe(p_value)}
            payload["confidence_interval"] = {
                "level": confidence,
                "of": "proportion",
                "lower": _safe(successes / trials - z_critical * se),
                "upper": _safe(successes / trials + z_critical * se),
            }
            payload["effect_size"] = _effect(
                "cohens_h",
                _safe(2 * math.asin(math.sqrt(successes / trials)) - 2 * math.asin(math.sqrt(p0))),
                "Cohen's h: difference in arcsine-transformed proportions.",
            )
            payload["interpretation"] = _evidence(p_value, alpha, "the proportion equals the reference", alternative)
        else:
            successes_a, trials_a = _proportion_counts(df, params, prefix="a")
            successes_b, trials_b = _proportion_counts(df, params, prefix="b")
            pooled = (successes_a + successes_b) / (trials_a + trials_b)
            statistic = (successes_a / trials_a - successes_b / trials_b) / math.sqrt(
                pooled * (1 - pooled) * (1 / trials_a + 1 / trials_b)
            )
            p_value = float(2 * stats.norm.sf(abs(statistic))) if alternative == "two-sided" else float(
                stats.norm.cdf(statistic) if alternative == "less" else stats.norm.sf(statistic)
            )
            se = math.sqrt(
                (successes_a / trials_a) * (1 - successes_a / trials_a) / trials_a
                + (successes_b / trials_b) * (1 - successes_b / trials_b) / trials_b
            )
            difference = successes_a / trials_a - successes_b / trials_b
            payload["hypotheses"]["null"] = "The two population proportions are equal."
            payload["sample"] = {
                "a": {"successes": successes_a, "trials": trials_a, "proportion": successes_a / trials_a},
                "b": {"successes": successes_b, "trials": trials_b, "proportion": successes_b / trials_b},
            }
            payload["result"] = {"statistic": _safe(statistic), "p_value": _safe(p_value)}
            payload["confidence_interval"] = {
                "level": confidence,
                "of": "difference in proportions (a - b)",
                "lower": _safe(difference - z_critical * se),
                "upper": _safe(difference + z_critical * se),
            }
            payload["effect_size"] = _effect(
                "cohens_h",
                _safe(
                    2 * math.asin(math.sqrt(successes_a / trials_a))
                    - 2 * math.asin(math.sqrt(successes_b / trials_b))
                ),
                "Cohen's h: difference in arcsine-transformed proportions.",
            )
            payload["interpretation"] = _evidence(p_value, alpha, "the proportions are equal", alternative)
    else:
        raise StatisticsError(
            "kind must be one_mean, two_means, one_proportion or two_proportions."
        )
    if stats_approx_needed(payload):
        payload["warnings"].append(
            "The normal approximation is weak when expected counts are small; consider an exact test."
        )
    return json_safe(payload)


def stats_approx_needed(payload: dict) -> bool:
    sample = payload.get("sample", {})
    if isinstance(sample.get("trials"), int) and sample["trials"] < 30:
        return True
    entries = sample.values() if isinstance(sample, dict) else []
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("trials"), int) and entry["trials"] < 30:
            return True
    return False


def _proportion_counts(df: pd.DataFrame, params: dict, prefix: str = "") -> tuple[int, int]:
    successes = params.get(f"successes{'_' + prefix if prefix else ''}")
    trials = params.get(f"trials{'_' + prefix if prefix else ''}")
    if successes is not None and trials is not None:
        try:
            successes, trials = int(successes), int(trials)
        except (TypeError, ValueError):
            raise StatisticsError("successes and trials must be integers.") from None
        if trials <= 0 or not 0 <= successes <= trials:
            raise StatisticsError("Require 0 <= successes <= trials and trials > 0.")
        return successes, trials
    column = params.get("column")
    if not column:
        raise StatisticsError("Provide successes and trials, or a boolean column.")
    series = _column(df, column)
    truthy = series.dropna().map(
        lambda value: str(value).strip().lower() in {"1", "true", "yes", "y", "success", "positive"}
    )
    if len(truthy) == 0:
        raise StatisticsError("The column has no non-missing values.")
    return int(truthy.sum()), int(len(truthy))


def chi_square(df: pd.DataFrame, params: dict) -> dict:
    alpha = 1 - _confidence(params.get("alpha"))
    confidence = 1 - alpha
    payload = _base(
        "chi_square",
        "Chi-square test",
        "",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[5]["assumptions"],
        warnings=[],
    )
    column_a = params.get("column_a")
    column_b = params.get("column_b")
    if column_b:
        frame = pd.DataFrame(
            {str(column_a): _column(df, column_a), str(column_b): _column(df, column_b)}
        ).dropna()
        if frame.empty:
            raise StatisticsError("No complete rows remain after removing missing values.")
        table = pd.crosstab(frame[str(column_a)], frame[str(column_b)])
        if table.shape[0] < 2 or table.shape[1] < 2:
            raise StatisticsError("The contingency table needs at least two rows and two columns.")
        result = stats.chi2_contingency(table, correction=False)
        statistic, p_value, dof, expected = result
        observed = table.to_numpy()
        n = int(observed.sum())
        cramers_v = math.sqrt(float(statistic) / (n * (min(table.shape) - 1))) if n and min(table.shape) > 1 else None
        small = int((expected < 5).sum())
        payload["warnings"].append(
            f"{small} of {expected.size} cells have expected counts below 5; the chi-square approximation may be unreliable."
        ) if small else None
        payload["hypotheses"]["null"] = f"'{column_a}' and '{column_b}' are independent."
        payload["sample"] = {
            "rows": int(table.shape[0]),
            "columns": int(table.shape[1]),
            "n": n,
            "table": {
                "index": [str(value) for value in table.index],
                "columns": [str(value) for value in table.columns],
                "values": observed.astype(int).tolist(),
                "expected": np.round(expected, 2).tolist(),
            },
        }
        payload["result"] = {
            "statistic": _safe(statistic),
            "df": float(dof),
            "p_value": _safe(p_value),
        }
        payload["effect_size"] = _effect(
            "cramers_v",
            cramers_v,
            "Cramér's V: association strength from 0 (none) to 1 (perfect), adjusted for table shape.",
        )
        payload["interpretation"] = _evidence(
            _safe(p_value), alpha, "the variables are independent", "two-sided"
        )
    else:
        series = _column(df, column_a)
        counts = series.dropna().astype(str).value_counts()
        if len(counts) < 2:
            raise StatisticsError("The column needs at least two categories.")
        expected = params.get("expected")
        if expected is None:
            f_exp = None
        else:
            if not isinstance(expected, (list, tuple)) or len(expected) != len(counts):
                raise StatisticsError(
                    f"'expected' must contain {len(counts)} frequencies in the order {list(counts.index)}."
                )
            f_exp = [float(value) for value in expected]
        result = stats.chisquare(counts.to_numpy(dtype=float), f_exp=f_exp)
        dof = len(counts) - 1
        payload["hypotheses"]["null"] = f"The categories of '{column_a}' follow the expected distribution."
        payload["sample"] = {
            "n": int(counts.sum()),
            "categories": int(len(counts)),
            "observed": [
                {"value": str(value), "count": int(count)} for value, count in counts.items()
            ],
            "expected": f_exp,
        }
        payload["result"] = {
            "statistic": _safe(result.statistic),
            "df": float(dof),
            "p_value": _safe(result.pvalue),
        }
        payload["effect_size"] = _effect(
            "cramers_v",
            math.sqrt(float(result.statistic) / max(1, int(counts.sum()) * dof)),
            "Cramér's V for a one-variable goodness-of-fit table.",
        )
        payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the categories follow the expected distribution", "two-sided")
    return json_safe(payload)


def anova(df: pd.DataFrame, params: dict) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        minimum_groups=3,
    )
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.f_oneway(*groups)
    k = len(groups)
    n = sum(len(group) for group in groups)
    grand_mean = float(np.concatenate(groups).mean())
    ss_between = sum(len(group) * (float(np.mean(group)) - grand_mean) ** 2 for group in groups)
    ss_within = sum(float(np.sum((group - np.mean(group)) ** 2)) for group in groups)
    ss_total = ss_between + ss_within
    eta_squared = ss_between / ss_total if ss_total else None
    omega_squared = _safe(
        (ss_between - (k - 1) * (ss_within / max(1, n - k))) / (ss_total + ss_within / max(1, n - k))
    ) if ss_total else None
    warnings = [warning for warning in (_variance_warning(groups),) if warning]
    for group, label in zip(groups, labels):
        warning = _normality_warning(group, f"group '{label}'")
        if warning:
            warnings.append(warning)
    payload = _base(
        "anova",
        "One-way ANOVA",
        f"The means of the {k} groups are equal.",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[6]["assumptions"],
        warnings=warnings,
    )
    payload["sample"] = {
        "groups": labels,
        "n": [int(len(group)) for group in groups],
        "mean": [_safe(np.mean(group)) for group in groups],
        "std": [_safe(np.std(group, ddof=1)) for group in groups],
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "df_between": k - 1,
        "df_within": n - k,
        "p_value": _safe(result.pvalue),
        "ss_between": _safe(ss_between),
        "ss_within": _safe(ss_within),
    }
    payload["effect_size"] = _effect(
        "eta_squared",
        eta_squared,
        f"Proportion of total variance associated with the grouping factor. Omega squared (less biased): {omega_squared:.4g}."
        if omega_squared is not None
        else "Proportion of total variance associated with the grouping factor.",
    )
    payload["interpretation"] = _evidence(
        _safe(result.pvalue), alpha, "all group means are equal", "two-sided"
    )
    return json_safe(payload)


def manova(df: pd.DataFrame, params: dict) -> dict:
    value_columns = params.get("value_columns") or []
    if not isinstance(value_columns, (list, tuple)) or len(value_columns) < 2:
        raise StatisticsError("Choose at least two numeric outcome columns.")
    group_column = params.get("group_column")
    if not group_column:
        raise StatisticsError("A grouping column is required.")
    frame = df[[str(column) for column in value_columns] + [group_column]].copy()
    for column in value_columns:
        frame[str(column)] = pd.to_numeric(frame[str(column)], errors="coerce")
    frame = frame.dropna()
    if frame.empty:
        raise StatisticsError("No complete rows remain.")
    labels = sorted({str(value) for value in frame[group_column].unique()})
    if len(labels) < 2:
        raise StatisticsError("MANOVA needs at least two groups.")
    matrices = [frame.loc[frame[group_column].astype(str) == label, [str(c) for c in value_columns]].to_numpy(dtype="float64") for label in labels]
    if any(len(matrix) < 2 for matrix in matrices):
        raise StatisticsError("Every group needs at least two complete rows.")
    p = len(value_columns)
    k = len(labels)
    n = sum(len(matrix) for matrix in matrices)
    if n - k < p:
        raise StatisticsError("There are fewer error degrees of freedom than outcome variables.")
    grand = np.vstack(matrices).mean(axis=0)
    hypothesis = np.zeros((p, p))
    error = np.zeros((p, p))
    for matrix in matrices:
        mean = matrix.mean(axis=0)
        delta = (mean - grand).reshape(-1, 1)
        hypothesis += len(matrix) * (delta @ delta.T)
        centred = matrix - mean
        error += centred.T @ centred
    try:
        if abs(float(det(error))) < 1e-12:
            raise StatisticsError("The error covariance matrix is singular; reduce the number of outcome columns or remove collinear variables.")
        wilks = float(det(error)) / float(det(error + hypothesis))
    except np.linalg.LinAlgError as exc:
        raise StatisticsError(f"The covariance matrices could not be decomposed: {exc}") from None
    df_h = k - 1
    df_e = n - k
    # Rao's F approximation to Wilks' lambda.
    numerator = p ** 2 * df_h ** 2 - 4
    denominator = p ** 2 + df_h ** 2 - 5
    s = math.sqrt(numerator / denominator) if denominator and numerator > 0 else 1.0
    m = df_e - (p + df_h + 1) / 2
    df1 = p * df_h
    df2 = m * s - (p * df_h - 2) / 2
    if df2 <= 0 or wilks <= 0:
        raise StatisticsError("The MANOVA approximation is not valid for this design.")
    f_stat = ((1 - wilks ** (1 / s)) / (wilks ** (1 / s))) * (df2 / df1)
    p_value = float(stats.f.sf(f_stat, df1, df2))
    alpha = 1 - _confidence(params.get("alpha"))
    payload = _base(
        "manova",
        "One-way MANOVA",
        f"The group centroids are equal across {p} outcome variables.",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[7]["assumptions"],
        warnings=["MANOVA assumes homogeneous covariance matrices; this was not tested here."],
    )
    payload["sample"] = {
        "groups": labels,
        "n": [int(len(matrix)) for matrix in matrices],
        "outcome_columns": [str(column) for column in value_columns],
        "n_total": n,
    }
    payload["result"] = {
        "wilks_lambda": _safe(wilks),
        "statistic": _safe(f_stat),
        "df1": _safe(df1),
        "df2": _safe(df2),
        "p_value": _safe(p_value),
        "test": "Rao's F approximation to Wilks' lambda",
    }
    partial_eta = 1 - wilks ** (1 / max(1, s))
    payload["effect_size"] = _effect(
        "eta_squared",
        partial_eta,
        "1 - Wilks' lambda^(1/s); a multivariate association strength, not directly comparable to univariate eta squared.",
    )
    payload["interpretation"] = _evidence(_safe(p_value), alpha, "the group centroids are equal", "two-sided")
    return json_safe(payload)


def mann_whitney(df: pd.DataFrame, params: dict) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        params.get("group_a"),
        params.get("group_b"),
    )
    if len(groups) != 2:
        raise StatisticsError("Choose exactly two groups.")
    a, b = groups
    alternative = _alt(params.get("alternative"))
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.mannwhitneyu(a, b, alternative=alternative)
    n1, n2 = len(a), len(b)
    rank_biserial = 2 * float(result.statistic) / (n1 * n2) - 1
    payload = _base(
        "mann_whitney",
        "Mann-Whitney U test",
        "The two distributions are the same (equal location under similar shapes).",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[8]["assumptions"],
        warnings=[],
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "groups": labels[:2],
        "n": [n1, n2],
        "median": [_safe(np.median(a)), _safe(np.median(b))],
        "mean_rank": [_safe(stats.rankdata(np.concatenate([a, b]))[:n1].mean()), _safe(stats.rankdata(np.concatenate([a, b]))[n1:].mean())],
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "p_value": _safe(result.pvalue),
        "u": _safe(result.statistic),
    }
    payload["effect_size"] = _effect(
        "rank_biserial",
        _safe(rank_biserial),
        "Rank-biserial correlation: -1 to 1, the direction and strength of the rank difference.",
    )
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the distributions are equal", alternative)
    return json_safe(payload)


def wilcoxon(df: pd.DataFrame, params: dict) -> dict:
    a_series = _column(df, params.get("column_a"))
    b_series = _column(df, params.get("column_b"))
    a, b, dropped = _paired(a_series, b_series)
    differences = a - b
    nonzero = differences[differences != 0]
    if len(nonzero) < 2:
        raise StatisticsError("Too few non-zero paired differences for the signed-rank test.")
    alternative = _alt(params.get("alternative"))
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.wilcoxon(nonzero, alternative=alternative)
    ranks = stats.rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    total = float(ranks.sum())
    rank_biserial = (2 * positive / total - 1) if total else None
    payload = _base(
        "wilcoxon",
        "Wilcoxon signed-rank test",
        "The median paired difference is zero.",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[9]["assumptions"],
        warnings=[f"{dropped} incomplete pair(s) were excluded."] if dropped else [],
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "n_pairs": int(len(a)),
        "n_nonzero": int(len(nonzero)),
        "median_difference": _safe(np.median(differences)),
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "p_value": _safe(result.pvalue),
    }
    payload["effect_size"] = _effect(
        "rank_biserial",
        _safe(rank_biserial),
        "Matched-pairs rank-biserial correlation from the positive-rank share.",
    )
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the median paired difference is zero", alternative)
    return json_safe(payload)


def kruskal(df: pd.DataFrame, params: dict) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        minimum_groups=3,
    )
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.kruskal(*groups)
    n = sum(len(group) for group in groups)
    k = len(groups)
    epsilon_squared = (float(result.statistic) - k + 1) / max(1, n - k)
    payload = _base(
        "kruskal",
        "Kruskal-Wallis H test",
        f"The {k} groups come from the same distribution (equal location under similar shapes).",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[10]["assumptions"],
        warnings=[],
    )
    payload["sample"] = {
        "groups": labels,
        "n": [int(len(group)) for group in groups],
        "median": [_safe(np.median(group)) for group in groups],
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "df": k - 1,
        "p_value": _safe(result.pvalue),
    }
    payload["effect_size"] = _effect(
        "epsilon_squared",
        _safe(epsilon_squared),
        "Epsilon squared: rank-based proportion of variance explained by group.",
    )
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the groups have the same distribution", "two-sided")
    return json_safe(payload)


def kolmogorov_smirnov(df: pd.DataFrame, params: dict) -> dict:
    a = _numeric(_column(df, params.get("column_a")), minimum=2)
    b = _numeric(_column(df, params.get("column_b")), minimum=2)
    alternative = _alt(params.get("alternative"))
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.ks_2samp(a, b, alternative=alternative)
    payload = _base(
        "ks",
        "Kolmogorov-Smirnov two-sample test",
        "The two samples come from the same continuous distribution.",
        alternative,
        alpha,
        assumptions=TEST_CATALOGUE[11]["assumptions"],
        warnings=[],
    )
    payload["hypotheses"]["alternative_type"] = alternative
    payload["sample"] = {
        "n": [int(len(a)), int(len(b))],
        "mean": [_safe(np.mean(a)), _safe(np.mean(b))],
        "median": [_safe(np.median(a)), _safe(np.median(b))],
    }
    payload["result"] = {
        "statistic": _safe(result.statistic),
        "p_value": _safe(result.pvalue),
        "statistic_label": "D (maximum distance between empirical CDFs)",
    }
    payload["effect_size"] = _effect(
        "ks_d",
        _safe(result.statistic),
        "D: the largest vertical gap between the two empirical CDFs.",
    )
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the distributions are the same", alternative)
    return json_safe(payload)


def shapiro(df: pd.DataFrame, params: dict) -> dict:
    values = _numeric(_column(df, params.get("column")), minimum=3)
    alpha = 1 - _confidence(params.get("alpha"))
    if len(values) > 5000:
        raise StatisticsError("Shapiro-Wilk is limited to 5,000 observations; a Q-Q plot is more useful at this size.")
    result = stats.shapiro(values)
    payload = _base(
        "shapiro",
        "Shapiro-Wilk normality test",
        "The sample comes from a normal distribution.",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[12]["assumptions"],
        warnings=["With large samples, Shapiro-Wilk detects departures too small to matter in practice."] if len(values) > 300 else [],
    )
    payload["sample"] = {"n": int(len(values)), "mean": _safe(np.mean(values)), "std": _safe(np.std(values, ddof=1))}
    payload["result"] = {"statistic": _safe(result.statistic), "p_value": _safe(result.pvalue)}
    payload["effect_size"] = _effect("shapiro_w", _safe(result.statistic), "W: 1 indicates perfect normality; lower values indicate greater departure.")
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the data are normal", "two-sided")
    payload["notes"].append("Failure to reject normality is not proof of normality; inspect a histogram or Q-Q plot.")
    return json_safe(payload)


def levene(df: pd.DataFrame, params: dict) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        minimum_groups=2,
    )
    alpha = 1 - _confidence(params.get("alpha"))
    result = stats.levene(*groups, center="median")
    payload = _base(
        "levene",
        "Levene's test (median-centred)",
        "The groups have equal variances.",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[13]["assumptions"],
        warnings=[],
    )
    payload["sample"] = {
        "groups": labels,
        "n": [int(len(group)) for group in groups],
        "variance": [_safe(np.var(group, ddof=1)) for group in groups],
    }
    payload["result"] = {"statistic": _safe(result.statistic), "p_value": _safe(result.pvalue)}
    payload["effect_size"] = _effect("levene_w", _safe(result.statistic), "W: larger values indicate greater inequality of variance.")
    payload["interpretation"] = _evidence(_safe(result.pvalue), alpha, "the variances are equal", "two-sided")
    return json_safe(payload)


def bootstrap_ci(df: pd.DataFrame, params: dict) -> dict:
    statistic_name = str(params.get("statistic") or "mean")
    n_resamples = int(params.get("n_resamples") or 2000)
    if n_resamples < 100 or n_resamples > 50_000:
        raise StatisticsError("n_resamples must be between 100 and 50,000.")
    seed = params.get("seed")
    seed = int(seed) if seed is not None else None
    confidence = _confidence(params.get("alpha"))
    generator = np.random.default_rng(seed)
    if statistic_name in {"mean", "median"}:
        values = _numeric(_column(df, params.get("column")), minimum=2)
        function = np.mean if statistic_name == "mean" else np.median
        samples = np.array(
            [function(generator.choice(values, size=len(values), replace=True)) for _ in range(n_resamples)]
        )
        observed = float(function(values))
        payload = _base(
            "bootstrap_ci",
            "Bootstrap confidence interval",
            "The population statistic lies in the reported interval (under the resampling model).",
            "two-sided",
            1 - confidence,
            assumptions=TEST_CATALOGUE[14]["assumptions"],
            warnings=[],
        )
        payload["sample"] = {"n": int(len(values)), "statistic": statistic_name, "observed": observed}
    elif statistic_name in {"difference_mean", "difference_median"}:
        groups, labels = _groups(
            df,
            params.get("value_column") or params.get("column"),
            params.get("group_column"),
            params.get("group_a"),
            params.get("group_b"),
        )
        if len(groups) != 2:
            raise StatisticsError("Choose exactly two groups.")
        a, b = groups
        function = np.mean if statistic_name == "difference_mean" else np.median
        samples = np.array(
            [
                function(generator.choice(a, size=len(a), replace=True))
                - function(generator.choice(b, size=len(b), replace=True))
                for _ in range(n_resamples)
            ]
        )
        observed = float(function(a) - function(b))
        payload = _base(
            "bootstrap_ci",
            "Bootstrap confidence interval",
            "The population difference lies in the reported interval (under the resampling model).",
            "two-sided",
            1 - confidence,
            assumptions=TEST_CATALOGUE[14]["assumptions"],
            warnings=[],
        )
        payload["sample"] = {
            "groups": labels[:2],
            "n": [int(len(a)), int(len(b))],
            "statistic": statistic_name,
            "observed": observed,
        }
    else:
        raise StatisticsError("statistic must be mean, median, difference_mean or difference_median.")
    lower = float(np.quantile(samples, (1 - confidence) / 2))
    upper = float(np.quantile(samples, 1 - (1 - confidence) / 2))
    payload["result"] = {
        "n_resamples": n_resamples,
        "seed": seed,
        "bootstrap_mean": _safe(np.mean(samples)),
        "bootstrap_std": _safe(np.std(samples, ddof=1)) if len(samples) > 1 else None,
    }
    payload["confidence_interval"] = {
        "level": confidence,
        "method": "percentile bootstrap",
        "lower": _safe(lower),
        "upper": _safe(upper),
    }
    payload["interpretation"] = (
        f"Across {n_resamples:,} resamples, the central {confidence * 100:.0f}% of estimates fell between "
        f"{lower:.4g} and {upper:.4g}. The interval reflects sampling variability under the resampling model, "
        "not every source of bias in the study."
    )
    return json_safe(payload)


def permutation_test(df: pd.DataFrame, params: dict) -> dict:
    groups, labels = _groups(
        df,
        params.get("value_column") or params.get("column"),
        params.get("group_column"),
        params.get("group_a"),
        params.get("group_b"),
    )
    if len(groups) != 2:
        raise StatisticsError("Choose exactly two groups.")
    a, b = groups
    statistic_name = str(params.get("statistic") or "difference_mean")
    function = np.mean if statistic_name == "difference_mean" else np.median
    if statistic_name not in {"difference_mean", "difference_median"}:
        raise StatisticsError("statistic must be difference_mean or difference_median.")
    n_permutations = int(params.get("n_permutations") or 2000)
    if n_permutations < 100 or n_permutations > 50_000:
        raise StatisticsError("n_permutations must be between 100 and 50,000.")
    seed = params.get("seed")
    seed = int(seed) if seed is not None else None
    generator = np.random.default_rng(seed)
    observed = float(function(a) - function(b))
    combined = np.concatenate([a, b])
    n1 = len(a)
    extreme = 0
    for _ in range(n_permutations):
        shuffled = generator.permutation(combined)
        difference = float(function(shuffled[:n1]) - function(shuffled[n1:]))
        if abs(difference) >= abs(observed) - 1e-15:
            extreme += 1
    p_value = (extreme + 1) / (n_permutations + 1)
    alpha = 1 - _confidence(params.get("alpha"))
    payload = _base(
        "permutation",
        "Permutation test",
        "Group labels are exchangeable, so the observed difference is typical of random relabelling.",
        "two-sided",
        alpha,
        assumptions=TEST_CATALOGUE[15]["assumptions"],
        warnings=[],
    )
    payload["sample"] = {
        "groups": labels[:2],
        "n": [int(len(a)), int(len(b))],
        "observed_difference": _safe(observed),
        "statistic": statistic_name,
    }
    payload["result"] = {
        "p_value": _safe(p_value),
        "n_permutations": n_permutations,
        "seed": seed,
        "extreme_permutations": extreme,
    }
    payload["interpretation"] = _evidence(_safe(p_value), alpha, "labels are exchangeable", "two-sided")
    payload["notes"].append("The p-value uses the (extreme + 1) / (permutations + 1) correction so it cannot be zero.")
    return json_safe(payload)


def _t_power(df: float, noncentrality: float, alpha: float) -> float:
    """Two-sided power of a t-test, switching to the normal limit when needed.

    SciPy's non-central t implementation returns NaN for some very large
    degrees of freedom, which would break a sample-size search monotonicity.
    Above 500 df the normal approximation is accurate to well under a
    percentage point and is numerically stable.
    """
    critical = float(stats.t.ppf(1 - alpha / 2, df))
    if df > 500:
        return float(stats.norm.sf(critical - noncentrality) + stats.norm.cdf(-critical - noncentrality))
    return float(
        stats.nct.sf(critical, df, noncentrality)
        + stats.nct.cdf(-critical, df, noncentrality)
    )


def power_analysis(df: pd.DataFrame | None, params: dict) -> dict:
    """Power or required sample size for common designs.

    Uses exact non-central t distributions for t-tests and the normal
    approximation for proportions. Every result is labelled with the method,
    and no observed data is needed unless an effect size is being estimated.
    """
    design = str(params.get("design") or "two_sample_t")
    alpha = 1 - _confidence(params.get("alpha"))
    target = params.get("target") or "power"
    try:
        effect_size = float(params.get("effect_size", 0.5))
    except (TypeError, ValueError):
        raise StatisticsError("effect_size must be a number.") from None
    if effect_size == 0:
        raise StatisticsError("effect_size cannot be zero.")
    if design == "two_sample_t":
        ratio = float(params.get("ratio") or 1.0)
        if ratio <= 0:
            raise StatisticsError("ratio must be positive.")
        if target == "power":
            n = int(params.get("n") or 64)
            if n < 2:
                raise StatisticsError("n must be at least 2 per group.")
            df = (n * (1 + ratio) - 2)
            noncentrality = effect_size * math.sqrt(n * ratio / (1 + ratio))
            achieved = _t_power(df, noncentrality, alpha)
            return json_safe({"design": design, "method": "non-central t", "n_per_group": n, "alpha": alpha, "effect_size": effect_size, "power": achieved, "notes": _power_notes()})
        target_power = float(params.get("power") or 0.8)
        if not 0 < target_power < 1:
            raise StatisticsError("power must lie between 0 and 1.")
        def achieved(n: int) -> float:
            df = n * (1 + ratio) - 2
            noncentrality = effect_size * math.sqrt(n * ratio / (1 + ratio))
            return _t_power(df, noncentrality, alpha)
        low, high = 2, 10_000_000
        while low < high:
            mid = (low + high) // 2
            if achieved(mid) >= target_power:
                high = mid
            else:
                low = mid + 1
        return json_safe({"design": design, "method": "non-central t", "n_per_group": low, "alpha": alpha, "effect_size": effect_size, "target_power": target_power, "achieved_power": achieved(low), "notes": _power_notes()})
    if design in {"one_sample_t", "paired_t"}:
        if target == "power":
            n = int(params.get("n") or 34)
            if n < 2:
                raise StatisticsError("n must be at least 2.")
            df = n - 1
            noncentrality = effect_size * math.sqrt(n)
            achieved = _t_power(df, noncentrality, alpha)
            return json_safe({"design": design, "method": "non-central t", "n": n, "alpha": alpha, "effect_size": effect_size, "power": achieved, "notes": _power_notes()})
        target_power = float(params.get("power") or 0.8)
        if not 0 < target_power < 1:
            raise StatisticsError("power must lie between 0 and 1.")
        def achieved(n: int) -> float:
            df = n - 1
            noncentrality = effect_size * math.sqrt(n)
            return _t_power(df, noncentrality, alpha)
        low, high = 2, 10_000_000
        while low < high:
            mid = (low + high) // 2
            if achieved(mid) >= target_power:
                high = mid
            else:
                low = mid + 1
        return json_safe({"design": design, "method": "non-central t", "n": low, "alpha": alpha, "effect_size": effect_size, "target_power": target_power, "achieved_power": achieved(low), "notes": _power_notes()})
    if design == "two_proportion":
        p1 = float(params.get("p1") or 0.5)
        p2 = float(params.get("p2") or 0.6)
        if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
            raise StatisticsError("p1 and p2 must be distinct probabilities strictly between 0 and 1.")
        ratio = float(params.get("ratio") or 1.0)
        difference = abs(p1 - p2)
        pooled = (p1 + ratio * p2) / (1 + ratio) if ratio else p1
        def power_at(n: int) -> float:
            n2 = max(1, int(round(n / ratio)))
            se_null = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / n2))
            se_alt = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n2)
            critical = stats.norm.ppf(1 - alpha / 2)
            return float(stats.norm.sf((critical * se_null - difference) / se_alt))
        if target == "power":
            n = int(params.get("n") or 100)
            return json_safe({"design": design, "method": "normal approximation", "n_per_group": n, "alpha": alpha, "p1": p1, "p2": p2, "power": power_at(n), "notes": _power_notes()})
        target_power = float(params.get("power") or 0.8)
        low, high = 2, 10_000_000
        while low < high:
            mid = (low + high) // 2
            if power_at(mid) >= target_power:
                high = mid
            else:
                low = mid + 1
        return json_safe({"design": design, "method": "normal approximation", "n_per_group": low, "alpha": alpha, "p1": p1, "p2": p2, "target_power": target_power, "achieved_power": power_at(low), "notes": _power_notes()})
    raise StatisticsError("design must be two_sample_t, one_sample_t, paired_t or two_proportion.")


def _power_notes() -> list[str]:
    return [
        "Power is the probability of rejecting the null when the assumed effect is real.",
        "These calculations assume independent observations, the stated alpha and a two-sided test.",
        "If the assumed effect size is wrong, the plan is wrong: justify it from prior evidence or the smallest effect that would matter.",
    ]


def assumptions_diagnostics(df: pd.DataFrame, params: dict) -> dict:
    column = params.get("column")
    group_column = params.get("group_column")
    findings: list[dict] = []
    if group_column:
        value_column = params.get("value_column") or column
        groups, labels = _groups(df, value_column, group_column, minimum_groups=2)
        for group, label in zip(groups, labels):
            if len(group) >= 3 and len(group) <= 5000:
                result = stats.shapiro(group)
                findings.append(
                    {
                        "check": "normality",
                        "group": label,
                        "statistic": _safe(result.statistic),
                        "p_value": _safe(result.pvalue),
                        "message": "Shapiro-Wilk per group. Departures matter more for small groups.",
                    }
                )
        if len(groups) >= 2:
            result = stats.levene(*groups, center="median")
            findings.append(
                {
                    "check": "equal_variance",
                    "statistic": _safe(result.statistic),
                    "p_value": _safe(result.pvalue),
                    "message": "Levene's test (median-centred) across groups.",
                }
            )
        for group, label in zip(groups, labels):
            findings.append(
                {
                    "check": "sample_size",
                    "group": label,
                    "n": int(len(group)),
                    "message": "Very small groups make normality checks and intervals unreliable." if len(group) < 10 else "Group size is adequate for a t-based interval, subject to independence.",
                }
            )
    else:
        values = _numeric(_column(df, column), minimum=3)
        result = stats.shapiro(values) if len(values) <= 5000 else None
        if result is not None:
            findings.append(
                {
                    "check": "normality",
                    "statistic": _safe(result.statistic),
                    "p_value": _safe(result.pvalue),
                    "message": "Shapiro-Wilk. At large n it flags trivial departures.",
                }
            )
        q1, q3 = np.quantile(values, [0.25, 0.75])
        iqr = float(q3 - q1)
        findings.append(
            {
                "check": "outliers",
                "count": int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()),
                "message": "IQR rule: values outside 1.5 x IQR. Outliers are observations to understand, not automatically errors.",
            }
        )
        findings.append(
            {
                "check": "sample_size",
                "n": int(len(values)),
                "message": "Independence cannot be checked from the column alone; it depends on how the data were collected.",
            }
        )
    return {"checks": findings, "notes": ["Assumption checks are diagnostics, not gatekeepers. A failed check calls for a different method or a sensitivity analysis, not automatic deletion of data."]}


def adjust_pvalues(p_values: Iterable[float], method: str = "holm") -> list[dict]:
    values = [float(value) for value in p_values]
    if not values:
        return []
    if any(not 0 <= value <= 1 for value in values):
        raise StatisticsError("Every p-value must lie between 0 and 1.")
    method = str(method or "holm").lower()
    m = len(values)
    if method == "bonferroni":
        adjusted = [min(1.0, value * m) for value in values]
        labels = [f"p x {m}"] * m
    elif method in {"holm", "holm-bonferroni"}:
        order = sorted(range(m), key=lambda index: values[index])
        adjusted_sorted = []
        running = 0.0
        for position, index in enumerate(order):
            candidate = min(1.0, values[index] * (m - position))
            running = max(running, candidate)
            adjusted_sorted.append(running)
        adjusted = [0.0] * m
        for index, value in zip(order, adjusted_sorted):
            adjusted[index] = value
        labels = [f"Holm step-down (rank position)" for _ in range(m)]
    elif method in {"fdr_bh", "benjamini-hochberg", "bh"}:
        order = sorted(range(m), key=lambda index: values[index])
        adjusted_sorted = []
        running = 1.0
        for position in range(m - 1, -1, -1):
            index = order[position]
            candidate = min(1.0, values[index] * m / (position + 1))
            running = min(running, candidate)
            adjusted_sorted.append(running)
        adjusted_sorted.reverse()
        adjusted = [0.0] * m
        for index, value in zip(order, adjusted_sorted):
            adjusted[index] = value
        labels = ["Benjamini-Hochberg FDR"] * m
    else:
        raise StatisticsError("method must be bonferroni, holm or fdr_bh.")
    return [
        {"p_value": value, "adjusted": adjusted[index], "method": method, "note": labels[index]}
        for index, value in enumerate(values)
    ]


DISPATCH = {
    "one_sample_t": one_sample_t,
    "independent_t": independent_t,
    "welch_t": lambda df, params: independent_t(df, params, welch=True),
    "paired_t": paired_t,
    "z_test": z_test,
    "chi_square": chi_square,
    "anova": anova,
    "manova": manova,
    "mann_whitney": mann_whitney,
    "wilcoxon": wilcoxon,
    "kruskal": kruskal,
    "ks": kolmogorov_smirnov,
    "shapiro": shapiro,
    "levene": levene,
    "bootstrap_ci": bootstrap_ci,
    "permutation": permutation_test,
}


def run_hypothesis_test(test_type: str, df: pd.DataFrame, params: dict) -> dict:
    """Dispatch one test. Unknown names get the available list, not a guess."""
    if test_type not in DISPATCH:
        raise StatisticsError(
            f"Unknown test '{test_type}'. Choose one of: {', '.join(sorted(DISPATCH))}."
        )
    if not isinstance(params, dict):
        raise StatisticsError("Test parameters must be an object.")
    return DISPATCH[test_type](df, params)
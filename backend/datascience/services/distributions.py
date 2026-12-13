"""Probability-distribution calculations backed by SciPy.

Every distribution exposes the same interface: parameters with defaults,
density/probability mass, cumulative probability, quantiles, sampling,
fitting and a goodness-of-fit diagnostic. Discrete distributions report a
probability *mass* function; the response says which one applies instead of
pretending a PMF is a density.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from core.ml.io import json_safe

#: Registry. ``params`` uses SciPy's names. The first shape parameters are
#: required; ``loc`` and ``scale`` always exist and have per-family defaults.
DISTRIBUTIONS: dict[str, dict[str, Any]] = {
    "normal": {
        "label": "Normal",
        "discrete": False,
        "params": {"loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "loc": "Mean (centre).",
            "scale": "Standard deviation; must be positive.",
        },
    },
    "binomial": {
        "label": "Binomial",
        "discrete": True,
        "params": {"n": 10, "p": 0.5},
        "param_descriptions": {
            "n": "Number of independent trials; a positive integer.",
            "p": "Probability of success on each trial, between 0 and 1.",
        },
    },
    "poisson": {
        "label": "Poisson",
        "discrete": True,
        "params": {"mu": 3.0},
        "param_descriptions": {"mu": "Expected number of events in the interval; positive."},
    },
    "uniform": {
        "label": "Uniform",
        "discrete": False,
        "params": {"loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "loc": "Lower bound.",
            "scale": "Width of the interval; positive.",
        },
    },
    "exponential": {
        "label": "Exponential",
        "discrete": False,
        "params": {"loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "loc": "Shift (usually 0).",
            "scale": "Mean waiting time; positive.",
        },
    },
    "gamma": {
        "label": "Gamma",
        "discrete": False,
        "params": {"a": 2.0, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "a": "Shape parameter; positive.",
            "loc": "Shift (usually 0).",
            "scale": "Scale parameter; positive.",
        },
    },
    "beta": {
        "label": "Beta",
        "discrete": False,
        "params": {"a": 2.0, "b": 2.0, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "a": "First shape parameter; positive.",
            "b": "Second shape parameter; positive.",
            "loc": "Lower bound of the support.",
            "scale": "Width of the support; positive.",
        },
    },
    "student_t": {
        "label": "Student's t",
        "discrete": False,
        "params": {"df": 10.0, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "df": "Degrees of freedom; positive.",
            "loc": "Centre.",
            "scale": "Scale; positive.",
        },
    },
    "chi_square": {
        "label": "Chi-square",
        "discrete": False,
        "params": {"df": 5.0, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "df": "Degrees of freedom; positive.",
            "loc": "Shift (usually 0).",
            "scale": "Scale (usually 1).",
        },
    },
    "f": {
        "label": "F",
        "discrete": False,
        "params": {"dfn": 5.0, "dfd": 10.0, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "dfn": "Numerator degrees of freedom; positive.",
            "dfd": "Denominator degrees of freedom; positive.",
            "loc": "Shift (usually 0).",
            "scale": "Scale (usually 1).",
        },
    },
    "lognormal": {
        "label": "Log-normal",
        "discrete": False,
        "params": {"s": 0.5, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "s": "Shape parameter (standard deviation of the underlying normal); positive.",
            "loc": "Shift (usually 0).",
            "scale": "Scale (usually 1); positive.",
        },
    },
    "weibull": {
        "label": "Weibull (minimum)",
        "discrete": False,
        "params": {"c": 1.5, "loc": 0.0, "scale": 1.0},
        "param_descriptions": {
            "c": "Shape parameter; positive.",
            "loc": "Shift (usually 0).",
            "scale": "Scale parameter; positive.",
        },
    },
}

#: SciPy frozen-distribution argument order for ``.fit()`` results.
_FIT_ORDER: dict[str, tuple[str, ...]] = {
    "normal": ("loc", "scale"),
    "uniform": ("loc", "scale"),
    "exponential": ("loc", "scale"),
    "gamma": ("a", "loc", "scale"),
    "beta": ("a", "b", "loc", "scale"),
    "student_t": ("df", "loc", "scale"),
    "chi_square": ("df", "loc", "scale"),
    "f": ("dfn", "dfd", "loc", "scale"),
    "lognormal": ("s", "loc", "scale"),
    "weibull": ("c", "loc", "scale"),
}


class DistributionError(ValueError):
    """A user-correctable problem with a distribution request."""


def available_distributions() -> list[dict]:
    return [
        {
            "name": name,
            "label": spec["label"],
            "discrete": spec["discrete"],
            "parameters": spec["params"],
            "parameter_descriptions": spec["param_descriptions"],
        }
        for name, spec in DISTRIBUTIONS.items()
    ]


def _spec(name: str) -> dict:
    if name not in DISTRIBUTIONS:
        raise DistributionError(
            f"Unknown distribution '{name}'. Choose one of: {', '.join(DISTRIBUTIONS)}."
        )
    return DISTRIBUTIONS[name]


def _coerce_parameters(name: str, parameters: dict | None) -> dict[str, float]:
    spec = _spec(name)
    merged = dict(spec["params"])
    for key, value in (parameters or {}).items():
        if key in merged:
            try:
                merged[key] = float(value)
            except (TypeError, ValueError):
                raise DistributionError(f"'{key}' must be a number.") from None
    for key, value in merged.items():
        if not math.isfinite(value):
            raise DistributionError(f"'{key}' must be finite.")
    if spec["discrete"]:
        if name == "binomial":
            n = merged["n"]
            if not float(n).is_integer() or n < 0:
                raise DistributionError("'n' must be a non-negative whole number of trials.")
            merged["n"] = int(n)
            if not 0 <= merged["p"] <= 1:
                raise DistributionError("'p' must lie between 0 and 1 inclusive.")
        if name == "poisson" and merged["mu"] <= 0:
            raise DistributionError("'mu' must be positive.")
    for key in ("scale",):
        if key in merged and merged[key] <= 0:
            raise DistributionError(f"'{key}' must be positive.")
    for key in ("df", "dfn", "dfd", "a", "b", "s", "c"):
        if key in merged and merged[key] <= 0:
            raise DistributionError(f"'{key}' must be positive.")
    return merged


def _frozen(name: str, parameters: dict[str, float]):
    spec = DISTRIBUTIONS[name]
    if name == "binomial":
        return stats.binom(parameters["n"], parameters["p"])
    if name == "poisson":
        return stats.poisson(parameters["mu"])
    args = [parameters[key] for key in spec["params"] if key not in {"loc", "scale"}]
    return getattr(stats, _SCIPY_NAMES[name])(*args, loc=parameters.get("loc", 0.0), scale=parameters.get("scale", 1.0))


_SCIPY_NAMES = {
    "normal": "norm",
    "binomial": "binom",
    "poisson": "poisson",
    "uniform": "uniform",
    "exponential": "expon",
    "gamma": "gamma",
    "beta": "beta",
    "student_t": "t",
    "chi_square": "chi2",
    "f": "f",
    "lognormal": "lognorm",
    "weibull": "weibull_min",
}


def _support(name: str, parameters: dict[str, float]) -> dict:
    frozen = _frozen(name, parameters)
    try:
        lower = float(frozen.ppf(0.0005))
        upper = float(frozen.ppf(0.9995))
    except (ValueError, OverflowError):
        return {"min": None, "max": None}
    if not math.isfinite(lower):
        lower = None
    if not math.isfinite(upper):
        upper = None
    return {"min": lower, "max": upper}


def _clean_array(values: Any, *, limit: int = 5000) -> list[float | None]:
    array = np.atleast_1d(np.asarray(values, dtype="float64"))[:limit]
    return [float(value) if math.isfinite(float(value)) else None for value in array]


def _grid(name: str, parameters: dict[str, float], points: int = 200) -> np.ndarray:
    spec = DISTRIBUTIONS[name]
    if spec["discrete"]:
        if name == "binomial":
            high = max(1, int(parameters["n"]))
            return np.arange(0, min(high, 5000) + 1)
        if name == "poisson":
            high = int(math.ceil(parameters["mu"] + 6 * math.sqrt(parameters["mu"]) + 5))
            return np.arange(0, min(max(high, 10), 5000) + 1)
    frozen = _frozen(name, parameters)
    try:
        lower = float(frozen.ppf(0.0005))
        upper = float(frozen.ppf(0.9995))
    except (ValueError, OverflowError):
        lower, upper = -5.0, 5.0
    if not math.isfinite(lower):
        lower = -5.0
    if not math.isfinite(upper) or upper <= lower:
        upper = lower + 10.0
    return np.linspace(lower, upper, max(50, min(points, 1000)))


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def evaluate(
    name: str,
    *,
    parameters: dict | None = None,
    action: str = "plot",
    points: Any = None,
    probability: dict | None = None,
    sample_size: int = 1000,
    seed: int | None = None,
    data: list | None = None,
) -> dict:
    """Evaluate one distribution action and return a JSON-safe payload."""
    spec = _spec(name)
    params = _coerce_parameters(name, parameters)
    frozen = _frozen(name, params)
    discrete = spec["discrete"]
    payload: dict[str, Any] = {
        "distribution": name,
        "label": spec["label"],
        "discrete": discrete,
        "parameters": params,
        "density_label": "probability mass" if discrete else "probability density",
        "support": _support(name, params),
    }
    if action == "plot":
        grid = _grid(name, params)
        density = frozen.pmf(grid) if discrete else frozen.pdf(grid)
        cumulative = frozen.cdf(grid)
        payload["plot"] = {
            "x": [float(value) for value in grid],
            "density": _clean_array(density),
            "cdf": _clean_array(cumulative),
        }
        payload["summary"] = {
            "mean": _safe_float(frozen.mean()),
            "variance": _safe_float(frozen.var()),
            "median": _safe_float(frozen.median()),
            "std": _safe_float(math.sqrt(frozen.var())) if _safe_float(frozen.var()) is not None else None,
        }
    elif action in {"pdf", "pmf", "cdf", "sf", "ppf"}:
        values = [] if points is None else list(points) if isinstance(points, (list, tuple)) else [points]
        if not values:
            raise DistributionError("Provide one or more 'points' for this action.")
        clean = []
        for value in values:
            try:
                clean.append(float(value))
            except (TypeError, ValueError):
                raise DistributionError("Every point must be a number.") from None
        array = np.asarray(clean, dtype="float64")
        if action == "pdf" and discrete:
            raise DistributionError(
                "The binomial and Poisson distributions have a probability mass function (pmf), not a density."
            )
        if action == "pmf" and not discrete:
            raise DistributionError(
                "A continuous distribution has a probability density function (pdf), not a mass function."
            )
        function = {
            "pdf": getattr(frozen, "pdf", None),
            "pmf": getattr(frozen, "pmf", None),
            "cdf": frozen.cdf,
            "sf": frozen.sf,
            "ppf": frozen.ppf,
        }[action]
        if function is None:
            raise DistributionError(
                f"This distribution has no {action} function; use the other probability function."
            )
        payload["points"] = clean
        payload["action"] = action
        payload["values"] = _clean_array(function(array))
    elif action == "interval":
        probability = probability or {}
        try:
            lower_p = float(probability.get("lower", 0.05))
            upper_p = float(probability.get("upper", 0.95))
        except (TypeError, ValueError):
            raise DistributionError("The interval bounds must be numbers between 0 and 1.") from None
        if not (0 <= lower_p < upper_p <= 1):
            raise DistributionError("Interval bounds must satisfy 0 <= lower < upper <= 1.")
        lower = float(frozen.ppf(lower_p))
        upper = float(frozen.ppf(upper_p))
        payload["interval"] = {
            "lower_probability": lower_p,
            "upper_probability": upper_p,
            "lower": _safe_float(lower),
            "upper": _safe_float(upper),
            "probability_between": _safe_float(upper_p - lower_p),
        }
    elif action == "sample":
        size = int(sample_size)
        if size < 1 or size > 100_000:
            raise DistributionError("Sample size must be between 1 and 100,000.")
        generator = np.random.default_rng(seed)
        values = frozen.rvs(size=size, random_state=generator)
        histogram = np.histogram(values, bins="auto")
        payload["sample"] = {
            "size": size,
            "seed": seed,
            "values_preview": _clean_array(values, limit=500),
            "mean": _safe_float(np.mean(values)),
            "std": _safe_float(np.std(values, ddof=1)) if size > 1 else None,
            "histogram": {
                "counts": [int(count) for count in histogram[0]],
                "edges": [float(edge) for edge in histogram[1]],
            },
        }
    elif action == "fit":
        values = _numeric_values(data)
        if len(values) < 5:
            raise DistributionError("Fitting needs at least five non-missing observations.")
        if name in {"binomial", "poisson"}:
            if name == "poisson":
                fitted = {"mu": float(np.mean(values))}
            else:
                n = params["n"]
                fitted = {"n": n, "p": float(min(1.0, max(0.0, np.mean(values) / n)))}
        else:
            if name == "f":
                raise DistributionError("Fitting an F distribution from data is not supported; set its parameters explicitly.")
            try:
                estimate = getattr(stats, _SCIPY_NAMES[name]).fit(values)
            except (ValueError, FloatingPointError) as exc:
                raise DistributionError(f"The fit did not converge: {exc}") from None
            fitted = dict(zip(_FIT_ORDER[name], (float(value) for value in estimate)))
        payload["fit"] = {"parameters": fitted, "sample_size": len(values)}
    elif action == "goodness_of_fit":
        values = _numeric_values(data)
        if len(values) < 10:
            raise DistributionError("A goodness-of-fit check needs at least ten observations.")
        if discrete:
            statistic, p_value, detail = _discrete_gof(name, values, params)
        else:
            result = stats.kstest(values, frozen.cdf)
            statistic, p_value = float(result.statistic), float(result.pvalue)
            detail = {"test": "Kolmogorov-Smirnov", "sample_size": len(values)}
        payload["goodness_of_fit"] = {
            "statistic": _safe_float(statistic),
            "p_value": _safe_float(p_value),
            "detail": detail,
            "interpretation": (
                "A small p-value indicates the data are unlikely under the fitted distribution. "
                "It does not prove the distribution is wrong, and a large p-value does not prove "
                "the distribution is right."
            ),
        }
    else:
        raise DistributionError(
            "Unknown action. Use plot, pdf, pmf, cdf, sf, ppf, interval, sample, fit or goodness_of_fit."
        )
    payload["notes"] = _notes(name, discrete)
    return json_safe(payload)


def _numeric_values(data: list | None) -> np.ndarray:
    if not data:
        raise DistributionError("Provide the observed 'data' values for this action.")
    try:
        values = np.asarray([float(value) for value in data if value is not None], dtype="float64")
    except (TypeError, ValueError):
        raise DistributionError("Every observation must be numeric.") from None
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise DistributionError("No finite observations were supplied.")
    return values


def _discrete_gof(name: str, values: np.ndarray, params: dict) -> tuple[float, float, dict]:
    frozen = _frozen(name, params)
    if name == "binomial":
        categories = np.arange(0, int(params["n"]) + 1)
        observed = np.array([(values == value).sum() for value in categories], dtype=float)
        expected = frozen.pmf(categories) * len(values)
    else:
        maximum = int(max(values.max(), params["mu"] + 6 * math.sqrt(params["mu"])))
        categories = np.arange(0, maximum + 1)
        observed = np.array([(values == value).sum() for value in categories], dtype=float)
        expected = frozen.pmf(categories) * len(values)
    # Pool tail categories until every expected count is at least 5.
    keep = expected >= 5
    if keep.any():
        last = int(np.flatnonzero(keep)[-1])
        observed = np.concatenate([observed[: last + 1], [observed[last + 1 :].sum()]])
        expected = np.concatenate([expected[: last + 1], [expected[last + 1 :].sum()]])
    if len(observed) < 2 or expected.sum() <= 0:
        raise DistributionError("There are too few categories for a chi-square goodness-of-fit test.")
    result = stats.chisquare(observed, f_exp=expected)
    return float(result.statistic), float(result.pvalue), {
        "test": "Chi-square goodness of fit",
        "categories": int(len(observed)),
        "sample_size": int(len(values)),
    }


def _notes(name: str, discrete: bool) -> list[str]:
    notes = [
        "Parameters are those of the SciPy implementation; 'loc' shifts the support and 'scale' stretches it.",
    ]
    if discrete:
        notes.append("This is a discrete distribution: probabilities are masses at whole-number outcomes.")
    if name == "normal":
        notes.append("The normal distribution is symmetric and unbounded; real measurements may be bounded or skewed.")
    if name in {"student_t", "f", "chi_square"}:
        notes.append("This distribution arises from ratios of sums of squares; its degrees of freedom describe those components.")
    return notes
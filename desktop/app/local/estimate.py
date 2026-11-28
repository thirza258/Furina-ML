"""Hardware-aware training readiness.

The desktop's built-in engine is scikit-learn, which trains on CPU. Estimates
here are deliberately labelled as heuristics: they use dataset shape and CPU
count, not a profiler. Nothing in the UI should present them as exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

READY = "ready"
WARNING = "warning"
BLOCKED = "blocked"

# Rough per-row cost multipliers by algorithm family, in microseconds per row
# per feature. They exist to rank configurations, not to promise a wall clock.
_FAMILY_COST = {
    "linear": 0.9,
    "tree": 2.4,
    "ensemble": 6.0,
    "nearest": 1.6,
    "svm": 9.0,
    "neural": 12.0,
    "naive": 0.5,
    "other": 3.0,
}


def _family_for(algorithm: str) -> str:
    key = str(algorithm or "").lower()
    if any(token in key for token in ("logistic", "linear", "ridge", "lasso", "sgd", "bayes")):
        return "linear"
    if any(token in key for token in ("forest", "boost", "xgb", "lgbm", "gradient", "bagging", "extra")):
        return "ensemble"
    if "tree" in key:
        return "tree"
    if any(token in key for token in ("knn", "nearest", "centroid")):
        return "nearest"
    if "sv" in key:
        return "svm"
    if "mlp" in key or "neural" in key:
        return "neural"
    if "naive" in key:
        return "naive"
    return "other"


@dataclass
class TrainingEstimate:
    rows: int
    features: int
    cpu_cores: int
    cv_folds: int
    estimated_ram_mb: int
    estimated_seconds: float
    level: str = READY
    notes: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        minutes = self.estimated_seconds / 60
        duration = f"~{minutes:.0f} min" if minutes >= 1 else "under a minute"
        return f"{duration} · ~{self.estimated_ram_mb / 1024:.1f} GB RAM"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "features": self.features,
            "cpu_cores": self.cpu_cores,
            "cv_folds": self.cv_folds,
            "estimated_ram_mb": self.estimated_ram_mb,
            "estimated_seconds": round(self.estimated_seconds, 1),
            "level": self.level,
            "notes": list(self.notes),
            "suggestions": list(self.suggestions),
        }


def estimate_training(
    rows: int,
    features: int,
    *,
    algorithm: str = "",
    cv_folds: int = 0,
    available_ram_mb: int = 0,
    cpu_cores: int = 1,
) -> TrainingEstimate:
    rows = max(1, int(rows or 1))
    features = max(1, int(features or 1))
    cores = max(1, int(cpu_cores or 1))
    folds = max(0, int(cv_folds or 0))
    family = _family_for(algorithm)
    multiplier = _FAMILY_COST.get(family, 3.0)

    # A model copy, the feature stack and per-fold scratch space.
    ram_mb = int(60 + rows * features * 8 * 1.8 / (1024 * 1024) + rows * 0.002)
    ram_mb = max(ram_mb, 120)
    per_fold = max(1, folds) if folds >= 2 else 1
    ram_mb += 30 * per_fold

    seconds = (rows * features * multiplier / 1_000_000) / max(1.0, cores ** 0.7)
    seconds = max(0.2, seconds) * (folds if folds >= 2 else 1)

    estimate = TrainingEstimate(
        rows=rows,
        features=features,
        cpu_cores=cores,
        cv_folds=folds,
        estimated_ram_mb=ram_mb,
        estimated_seconds=seconds,
    )

    if available_ram_mb:
        if ram_mb > available_ram_mb * 0.9:
            estimate.level = BLOCKED
            estimate.notes.append(
                f"Estimated RAM ({ram_mb / 1024:.1f} GB) is close to or above what is "
                f"available ({available_ram_mb / 1024:.1f} GB)."
            )
            estimate.suggestions.extend(
                [
                    "Reduce cross-validation folds or disable CV.",
                    "Close memory-heavy applications before starting.",
                    "Run this configuration on a remote Furina-ML server with more RAM.",
                ]
            )
        elif ram_mb > available_ram_mb * 0.65:
            estimate.level = WARNING
            estimate.notes.append(
                "This configuration may put the machine under memory pressure."
            )
            estimate.suggestions.append("Close unused applications before training.")
    if rows < 50:
        estimate.level = WARNING if estimate.level == READY else estimate.level
        estimate.notes.append(
            f"Only {rows} rows are available. Metrics will be noisy and may not generalize."
        )
    if rows * features > 20_000_000:
        estimate.level = WARNING if estimate.level == READY else estimate.level
        estimate.notes.append(
            "This is a large tabular fit. Consider a remote server if the desktop becomes unresponsive."
        )
    if not estimate.notes:
        estimate.notes.append(
            "Rough estimate only. The built-in scikit-learn engine trains on CPU; "
            "actual time depends on the algorithm and the data."
        )
    return estimate


@dataclass
class ProviderRecommendation:
    provider: str
    reason: str


def recommend_provider(
    estimate: TrainingEstimate,
    *,
    remote_servers: Iterable[str] = (),
    available_ram_mb: int = 0,
    platform_mode: str = "local",
) -> ProviderRecommendation:
    servers = list(remote_servers)
    if platform_mode == "remote":
        return ProviderRecommendation("remote", "Remote-only mode is selected in Settings.")
    if platform_mode == "local" or not servers:
        return ProviderRecommendation("local", "The built-in local engine is selected.")
    if estimate.level == BLOCKED:
        return ProviderRecommendation(
            "remote",
            "The local machine may not have enough memory for this configuration.",
        )
    if available_ram_mb and estimate.estimated_ram_mb > available_ram_mb * 0.7:
        return ProviderRecommendation(
            "remote",
            "The local machine is close to its memory limit; a configured remote server is available.",
        )
    return ProviderRecommendation(
        "local",
        "The configuration fits comfortably in local resources.",
    )
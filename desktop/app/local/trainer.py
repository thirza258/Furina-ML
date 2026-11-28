"""Local trainer: a thin orchestration layer around the shared ``core.ml``.

The fit itself is not reimplemented here. ``core.ml.trainer.train`` does the
work, exactly as it does in a Django job; this module only supplies stage
callbacks, cancellation checks, artifact persistence and a human-readable
report.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any, Callable

from app.core import shared
from app.core.jsonutil import jsonable
from app.core.paths import is_within
from app.execution.base import (
    ExecutionError,
    TrainingOutcome,
    TrainingRequest,
    friendly_exception,
)
from app.services.datasets import DatasetError, read_frame

ProgressFn = Callable[[str, float, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]

_RESULT_KEYS = (
    "task_type",
    "algorithm",
    "algorithm_label",
    "feature_columns",
    "effective_hyperparameters",
    "n_train",
    "n_test",
    "duration_ms",
    "metrics",
    "train_metrics",
    "cv",
    "classes",
    "confusion_matrix",
    "per_class",
    "feature_importance",
    "permutation_importance",
    "residual_sample",
    "input_schema",
    "warnings",
)


class TrainingCancelled(Exception):
    """Raised when the user cancels before the fit starts."""


class LocalTrainer:
    def __init__(
        self,
        *,
        project_root: Path,
        progress: ProgressFn | None = None,
        log: LogFn | None = None,
        should_cancel: CancelFn | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self._progress = progress or (lambda state, value, message: None)
        self._log = log or (lambda line: None)
        self._should_cancel = should_cancel or (lambda: False)

    def _check_cancel(self) -> None:
        if self._should_cancel():
            raise TrainingCancelled()

    def run(
        self,
        request: TrainingRequest,
        *,
        experiment_dir: Path,
    ) -> TrainingOutcome:
        started = time.perf_counter()
        experiment_dir = Path(experiment_dir).resolve()
        self._progress("preparing", 4, "Preparing the training environment")
        self._log("Preparing dataset and model configuration.")
        self._check_cancel()

        dataset_path = Path(request.dataset_file).expanduser().resolve()
        if not is_within(dataset_path, self.project_root):
            raise ExecutionError(
                "The dataset path is outside the active project.",
                suggestion="Re-import the dataset into this project and start again.",
            )
        if not dataset_path.is_file():
            raise ExecutionError(
                "The dataset file could not be found.",
                suggestion="Re-import the dataset, then retry the experiment.",
                details=str(dataset_path),
            )

        try:
            frame = read_frame(dataset_path)
        except DatasetError as exc:
            raise ExecutionError(str(exc)) from exc
        self._log(f"Loaded {len(frame):,} rows and {len(frame.columns)} columns.")
        self._check_cancel()

        if request.target_column not in frame.columns:
            raise ExecutionError(
                f"Column '{request.target_column}' is not in the dataset.",
                suggestion="Open the dataset and select the target column again.",
            )
        features = [
            name
            for name in (request.feature_columns or [])
            if name in frame.columns and name != request.target_column
        ]
        if not features:
            features = [
                str(name) for name in frame.columns if str(name) != request.target_column
            ]
        if not features:
            raise ExecutionError(
                "There are no feature columns left after removing the target.",
                suggestion="Add at least one feature column to the dataset.",
            )

        self._progress("preprocessing", 14, "Preprocessing features")
        self._log(
            f"Target: {request.target_column} · Features: {len(features)} · "
            f"Algorithm: {request.algorithm or 'auto'}"
        )
        self._check_cancel()

        try:
            trainer = shared.import_shared("trainer")
        except RuntimeError as exc:
            raise ExecutionError(str(exc)) from exc

        self._progress("training", 25, "Fitting the model")
        self._log("Fitting the model. The scikit-learn engine runs the fit as one call.")
        cv_folds = int(request.cv_folds or 0)
        try:
            result = trainer.train(
                frame,
                target_column=request.target_column,
                feature_columns=features,
                algorithm=request.algorithm,
                task_type=request.task_type,
                test_size=float(request.test_size),
                random_state=int(request.random_state),
                hyperparameters=dict(request.hyperparameters or {}),
                stratify=True,
                scale_features=bool(request.scale_features),
                cv_folds=cv_folds if cv_folds >= 2 else None,
            )
        except Exception as exc:  # noqa: BLE001 - translated for the UI
            self._log(f"Training failed: {exc}")
            raise friendly_exception(exc) from exc

        self._progress("evaluating", 82, "Evaluating the fitted model")
        artifact = result.get("artifact")
        if artifact is None:
            raise ExecutionError(
                "The trainer returned no model artifact.",
                suggestion="This is an internal Furina-ML problem. Open Diagnostics and report it.",
            )
        duration = round(time.perf_counter() - started, 2)
        payload = jsonable({key: result.get(key) for key in _RESULT_KEYS})
        payload["duration_seconds"] = duration
        self._log(
            "Evaluation finished: "
            + ", ".join(
                f"{name}={value:.4f}"
                for name, value in (payload.get("metrics") or {}).items()
                if isinstance(value, (int, float)) and name in ("accuracy", "f1", "r2", "rmse")
            )
        )
        # A cancel that arrives after the fit is honoured by saving the
        # checkpoint first and then reporting CANCELLED with a usable artifact.
        cancelled_after_fit = self._should_cancel()

        self._progress("saving", 92, "Saving the model and report")
        experiment_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = experiment_dir / "model.joblib"
        try:
            artifact_bytes = trainer.dump_artifact(artifact)
            artifact_path.write_bytes(artifact_bytes)
        except Exception as exc:  # noqa: BLE001
            raise ExecutionError(
                "The trained model could not be saved.",
                suggestion="Check free disk space and folder permissions, then retry.",
                details=f"{type(exc).__name__}: {exc}",
            ) from exc

        from app.core.jsonutil import write_json

        write_json(experiment_dir / "metrics.json", payload)
        config = request.to_dict()
        config.pop("dataset_file", None)
        write_json(experiment_dir / "config.json", config)
        report_path = experiment_dir / "report.md"
        report_path.write_text(
            _markdown_report(request, payload, artifact_path), encoding="utf-8"
        )
        self._log(f"Saved model artifact to {artifact_path.name}.")
        if payload.get("warnings"):
            for warning in payload["warnings"]:
                self._log(f"Warning: {warning}")
        self._progress("completed", 100, "Training completed")
        if cancelled_after_fit:
            self._log("Cancellation requested after the fit; the checkpoint above is usable.")
            self._progress("cancelled", 100, "Cancelled after checkpoint")
        return TrainingOutcome(
            metrics=dict(payload.get("metrics") or {}),
            task_type=str(payload.get("task_type") or request.task_type),
            algorithm_label=str(payload.get("algorithm_label") or request.algorithm),
            train_metrics=dict(payload.get("train_metrics") or {}),
            classes=list(payload.get("classes") or []),
            confusion_matrix=payload.get("confusion_matrix"),
            per_class=payload.get("per_class"),
            feature_importance=payload.get("feature_importance"),
            permutation_importance=payload.get("permutation_importance"),
            input_schema=list(payload.get("input_schema") or []),
            warnings=list(payload.get("warnings") or []),
            duration_seconds=duration,
            artifact_path=str(artifact_path),
            report_path=str(report_path),
            cancelled=cancelled_after_fit,
        )


def _format_number(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _markdown_report(
    request: TrainingRequest, payload: dict[str, Any], artifact_path: Path
) -> str:
    metrics = payload.get("metrics") or {}
    train_metrics = payload.get("train_metrics") or {}
    lines = [
        f"# Experiment: {request.name or 'Training run'}",
        "",
        f"- **Project:** {request.project_name}",
        f"- **Dataset:** {request.dataset_name}",
        f"- **Algorithm:** {payload.get('algorithm_label') or request.algorithm}",
        f"- **Task:** {payload.get('task_type') or request.task_type}",
        f"- **Target column:** {request.target_column}",
        f"- **Features:** {len(payload.get('feature_columns') or [])}",
        f"- **Training rows:** {payload.get('n_train', 0):,}",
        f"- **Test rows:** {payload.get('n_test', 0):,}",
        f"- **Duration:** {_format_number(payload.get('duration_seconds'), 1)} s",
        f"- **Artifact:** `{artifact_path.name}`",
        "",
        "## Metrics (held-out test set)",
        "",
        "| Metric | Test | Train |",
        "| --- | ---: | ---: |",
    ]
    keys = list(dict.fromkeys([*metrics.keys(), *train_metrics.keys()]))
    for key in keys:
        lines.append(
            f"| {key} | {_format_number(metrics.get(key))} | "
            f"{_format_number(train_metrics.get(key))} |"
        )
    confidence = payload.get("confusion_matrix")
    if confidence and confidence.get("labels"):
        lines.extend(["", "## Confusion matrix", ""])
        labels = [str(label) for label in confidence["labels"]]
        lines.append("| actual \\ predicted | " + " | ".join(labels) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in labels) + " |")
        for label, row in zip(labels, confidence.get("matrix") or []):
            lines.append("| " + label + " | " + " | ".join(str(cell) for cell in row) + " |")
    if payload.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in payload["warnings"])
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- random_state: {request.random_state}",
            f"- test_size: {request.test_size}",
            f"- scale_features: {request.scale_features}",
            f"- cv_folds: {request.cv_folds or 'off'}",
            f"- hyperparameters: `{jsonable(request.hyperparameters)}`",
            "",
        ]
    )
    return "\n".join(lines)


def training_traceback(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:]
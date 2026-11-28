"""Execution-provider contract shared by local and remote training.

The UI never fits a model itself: it builds a :class:`TrainingRequest` and
hands it to a provider. This is the seam the PRD asks for, so an SSH or
container provider can be added later without touching a page.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.jsonutil import jsonable

#: Stages a job moves through. The order is also the progress order.
STATE_QUEUED = "queued"
STATE_PREPARING = "preparing"
STATE_DOWNLOADING = "downloading"
STATE_PREPROCESSING = "preprocessing"
STATE_TRAINING = "training"
STATE_EVALUATING = "evaluating"
STATE_SAVING = "saving"
STATE_COMPLETED = "completed"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"

ACTIVE_STATES = {
    STATE_QUEUED,
    STATE_PREPARING,
    STATE_DOWNLOADING,
    STATE_PREPROCESSING,
    STATE_TRAINING,
    STATE_EVALUATING,
    STATE_SAVING,
}
TERMINAL_STATES = {STATE_COMPLETED, STATE_FAILED, STATE_CANCELLED}


class ExecutionError(Exception):
    """An error with a user-facing explanation and, usually, a way forward."""

    def __init__(
        self,
        message: str,
        *,
        suggestion: str = "",
        details: str = "",
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.suggestion = str(suggestion)
        self.details = str(details)


@dataclass
class TrainingRequest:
    project_id: str
    project_name: str = ""
    dataset_id: str = ""
    dataset_name: str = ""
    dataset_file: str = ""
    dataset_rows: int = 0
    name: str = ""
    target_column: str = ""
    feature_columns: list[str] = field(default_factory=list)
    algorithm: str = ""
    task_type: str = "auto"
    test_size: float = 0.2
    random_state: int = 42
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    scale_features: bool = True
    cv_folds: int = 0
    provider: str = "local"
    server_id: str = ""
    server_name: str = ""
    remote_dataset_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(
            {
                "project_id": self.project_id,
                "project_name": self.project_name,
                "dataset_id": self.dataset_id,
                "dataset_name": self.dataset_name,
                "dataset_file": self.dataset_file,
                "dataset_rows": self.dataset_rows,
                "name": self.name,
                "target_column": self.target_column,
                "feature_columns": list(self.feature_columns),
                "algorithm": self.algorithm,
                "task_type": self.task_type,
                "test_size": self.test_size,
                "random_state": self.random_state,
                "hyperparameters": dict(self.hyperparameters),
                "scale_features": self.scale_features,
                "cv_folds": self.cv_folds,
                "provider": self.provider,
                "server_id": self.server_id,
                "server_name": self.server_name,
                "remote_dataset_id": self.remote_dataset_id,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingRequest":
        fields = {
            "project_id": "",
            "project_name": "",
            "dataset_id": "",
            "dataset_name": "",
            "dataset_file": "",
            "dataset_rows": 0,
            "name": "",
            "target_column": "",
            "feature_columns": [],
            "algorithm": "",
            "task_type": "auto",
            "test_size": 0.2,
            "random_state": 42,
            "hyperparameters": {},
            "scale_features": True,
            "cv_folds": 0,
            "provider": "local",
            "server_id": "",
            "server_name": "",
            "remote_dataset_id": "",
        }
        fields.update({key: value for key, value in data.items() if key in fields})
        return cls(**fields)


class ExecutionProvider(ABC):
    """Minimal contract every execution backend implements."""

    kind = "base"
    label = "Execution provider"

    @abstractmethod
    def submit_training(self, request: TrainingRequest) -> str:
        """Queue a training job and return its experiment id."""

    @abstractmethod
    def cancel(self, job_id: str) -> bool:
        """Ask a job to stop. Returns False when the provider cannot."""

    @abstractmethod
    def get_status(self, job_id: str) -> dict[str, Any] | None:
        """Return the current experiment record for a job, or None."""

    @abstractmethod
    def get_logs(self, job_id: str, limit: int = 2000) -> str:
        """Return recent training log lines."""

    @abstractmethod
    def get_metrics(self, job_id: str) -> dict[str, Any]:
        """Return the best-known metrics for a job (possibly empty)."""

    def download_artifact(self, job_id: str, destination: Path) -> Path | None:
        """Copy/download the trained artifact. Providers without one return None."""
        return None

    def shutdown(self) -> None:
        """Stop background work. Safe to call more than once."""

    def can_cancel(self) -> bool:
        return True


@dataclass
class TrainingOutcome:
    metrics: dict[str, Any]
    task_type: str = ""
    algorithm_label: str = ""
    train_metrics: dict[str, Any] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    confusion_matrix: dict[str, Any] | None = None
    per_class: list[dict[str, Any]] | None = None
    feature_importance: list[dict[str, Any]] | None = None
    permutation_importance: list[dict[str, Any]] | None = None
    input_schema: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    artifact_path: str = ""
    report_path: str = ""
    cancelled: bool = False


def friendly_exception(exc: BaseException) -> ExecutionError:
    """Translate a raw exception into something a user can act on."""
    text = str(exc) or exc.__class__.__name__
    lowered = text.lower()
    if "out of memory" in lowered or "memoryerror" in lowered:
        return ExecutionError(
            "The machine ran out of memory while training.",
            suggestion=(
                "Reduce the number of features or cross-validation folds, close other "
                "applications, or run this configuration on a remote server with more RAM."
            ),
            details=text,
        )
    if "cuda" in lowered:
        return ExecutionError(
            "CUDA reported an error during training.",
            suggestion=(
                "Check the GPU driver and the PyTorch CUDA build in Diagnostics. "
                "The built-in scikit-learn trainer runs on CPU and does not need CUDA."
            ),
            details=text,
        )
    if "permission" in lowered:
        return ExecutionError(
            "A file could not be written because of a permission problem.",
            suggestion="Choose a writable workspace in Settings or fix the folder permissions.",
            details=text,
        )
    if "no space left" in lowered:
        return ExecutionError(
            "The disk is full, so the training artifact could not be saved.",
            suggestion="Free disk space, then retry the experiment.",
            details=text,
        )
    if "dataset" in lowered or "column" in lowered or "target" in lowered:
        return ExecutionError(
            text,
            suggestion=(
                "Check that the dataset still contains the selected target and feature "
                "columns, then choose the columns again."
            ),
            details=text,
        )
    return ExecutionError(
        text,
        suggestion=(
            "Open the technical details and the training log. If the problem repeats, "
            "run Diagnostics and attach the report to a bug report."
        ),
        details=text,
    )
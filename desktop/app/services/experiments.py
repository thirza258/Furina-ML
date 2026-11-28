"""Experiment and training-run records.

Every submission, local or remote, gets one directory under the project's
``experiments/`` folder. The record is rewritten atomically at each stage, so
an application crash leaves an honest "was running" state that the next launch
can report and close instead of losing silently.
"""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.core.jsonutil import jsonable, read_json, utc_now, write_json
from app.core.paths import ensure_dir, is_within, slugify
from app.services.projects import Project

RECORD_NAME = "experiment.json"
LOG_NAME = "training.log"
ARTIFACT_NAME = "model.joblib"
REPORT_NAME = "report.md"

ACTIVE_STATES = {
    "queued",
    "preparing",
    "downloading",
    "preprocessing",
    "training",
    "evaluating",
    "saving",
}
TERMINAL_STATES = {"completed", "failed", "cancelled"}

STATE_LABELS = {
    "queued": "Queued",
    "preparing": "Preparing",
    "downloading": "Transferring",
    "preprocessing": "Preprocessing",
    "training": "Training",
    "evaluating": "Evaluating",
    "saving": "Saving",
    "completed": "Completed",
    "failed": "Failed",
    "cancelled": "Cancelled",
}


class ExperimentError(Exception):
    """A user-facing experiment problem."""


def _new_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"exp-{stamp}-{uuid.uuid4().hex[:4]}"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ExperimentStore:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.root = ensure_dir(project.experiments_dir)
        self._lock = threading.RLock()
        self._logger = logging.getLogger("furina.experiments")

    # -- paths ---------------------------------------------------------------
    def _dir_for(self, experiment_id: str) -> Path:
        clean = str(experiment_id or "").strip()
        if not clean or "/" in clean or "\\" in clean or clean.startswith("."):
            raise ExperimentError("That experiment id is not valid.")
        directory = (self.root / clean).resolve()
        if not is_within(directory, self.root):
            raise ExperimentError("That experiment is outside the project.")
        return directory

    def experiment_dir(self, record: dict[str, Any]) -> Path:
        return self._dir_for(str(record.get("id")))

    def log_path(self, record: dict[str, Any]) -> Path:
        return self._dir_for(str(record.get("id"))) / LOG_NAME

    def artifact_path(self, record: dict[str, Any]) -> Path:
        return self._dir_for(str(record.get("id"))) / ARTIFACT_NAME

    def report_path(self, record: dict[str, Any]) -> Path:
        return self._dir_for(str(record.get("id"))) / REPORT_NAME

    # -- persistence ---------------------------------------------------------
    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        directory = self._dir_for(str(record.get("id")))
        ensure_dir(directory)
        record["updated_at"] = utc_now()
        with self._lock:
            write_json(directory / RECORD_NAME, jsonable(record))
        return record

    def create(
        self,
        *,
        name: str,
        config: dict[str, Any],
        dataset_id: str = "",
        dataset_name: str = "",
        dataset_file: str = "",
        dataset_rows: int = 0,
        provider: str = "local",
        server_id: str = "",
        server_name: str = "",
    ) -> dict[str, Any]:
        experiment_id = _new_id()
        directory = ensure_dir(self._dir_for(experiment_id))
        now = _timestamp()
        record: dict[str, Any] = {
            "id": experiment_id,
            "name": str(name or f"Experiment {experiment_id[-4:]}").strip(),
            "project_id": self.project.id,
            "project_name": self.project.name,
            "dataset_id": str(dataset_id),
            "dataset_name": str(dataset_name),
            "dataset_file": str(dataset_file),
            "dataset_rows": int(dataset_rows or 0),
            "provider": str(provider or "local"),
            "server_id": str(server_id),
            "server_name": str(server_name),
            "config": jsonable(config),
            "state": "queued",
            "state_label": STATE_LABELS["queued"],
            "message": "Queued",
            "progress": 0.0,
            "state_history": [{"state": "queued", "at": now, "message": "Queued"}],
            "metrics": {},
            "train_metrics": {},
            "classes": [],
            "confusion_matrix": None,
            "per_class": None,
            "feature_importance": None,
            "permutation_importance": None,
            "input_schema": [],
            "warnings": [],
            "error": "",
            "suggested_action": "",
            "technical_details": "",
            "remote_run_id": "",
            "artifact_file": "",
            "report_file": "",
            "checkpoint": "",
            "cancel_requested": False,
            "created_at": now,
            "started_at": "",
            "finished_at": "",
            "updated_at": now,
            "duration_seconds": 0.0,
        }
        self.save(record)
        self.append_log(record, f"Experiment {record['id']} created on {provider}.")
        return record

    def get(self, experiment_id: str) -> dict[str, Any]:
        payload = read_json(self._dir_for(experiment_id) / RECORD_NAME)
        if not isinstance(payload, dict):
            raise ExperimentError("That experiment's record could not be read.")
        return payload

    def list(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return records
        for directory in self.root.iterdir():
            if not directory.is_dir() or not (directory / RECORD_NAME).is_file():
                continue
            payload = read_json(directory / RECORD_NAME)
            if isinstance(payload, dict) and payload.get("id"):
                records.append(payload)
        records.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return records

    def active(self) -> list[dict[str, Any]]:
        return [
            record
            for record in self.list()
            if str(record.get("state")) in ACTIVE_STATES
        ]

    def terminal(self) -> list[dict[str, Any]]:
        return [
            record
            for record in self.list()
            if str(record.get("state")) in TERMINAL_STATES
        ]

    # -- state ---------------------------------------------------------------
    def update_state(
        self,
        record: dict[str, Any],
        state: str,
        *,
        message: str = "",
        progress: float | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        now = _timestamp()
        record["state"] = state
        record["state_label"] = STATE_LABELS.get(state, state.title())
        record["message"] = message or record["state_label"]
        if progress is not None:
            record["progress"] = max(0.0, min(100.0, float(progress)))
        record.update(jsonable(fields))
        history = list(record.get("state_history") or [])
        history.append({"state": state, "at": now, "message": record["message"]})
        record["state_history"] = history[-60:]
        if state in ACTIVE_STATES and not record.get("started_at"):
            record["started_at"] = now
        if state in TERMINAL_STATES:
            record["finished_at"] = now
            try:
                started = datetime.fromisoformat(str(record.get("started_at")))
                finished = datetime.fromisoformat(now)
                record["duration_seconds"] = max(
                    0.0, (finished - started).total_seconds()
                )
            except (ValueError, TypeError):
                record["duration_seconds"] = 0.0
        self.save(record)
        return record

    def append_log(self, record: dict[str, Any], line: str) -> None:
        clean = str(line or "").rstrip()
        if not clean:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        entry = f"[{stamp}] {clean}\n"
        path = self.log_path(record)
        ensure_dir(path.parent)
        with self._lock:
            try:
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(entry)
            except OSError as exc:
                self._logger.warning("Could not write training log: %s", exc)

    def read_log(self, record: dict[str, Any], limit: int = 2000) -> str:
        path = self.log_path(record)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        lines = text.splitlines()
        if len(lines) > limit:
            lines = lines[-limit:]
        return "\n".join(lines)

    # -- lifecycle -----------------------------------------------------------
    def recover_interrupted(self) -> list[dict[str, Any]]:
        """Close records left active by a previous process. Returns what changed."""
        recovered: list[dict[str, Any]] = []
        for record in self.active():
            artifact = self.artifact_path(record)
            state = str(record.get("state"))
            if artifact.is_file():
                record["checkpoint"] = "A model artifact from this run exists on disk."
            message = {
                "queued": "The application closed before this job started.",
                "training": "The application closed while this job was running.",
            }.get(state, "The application closed before this job finished.")
            if str(record.get("provider")) == "remote":
                suggestion = (
                    "Retry the experiment, or check the server's run list for a run that "
                    "completed before the desktop connection was lost."
                )
            else:
                suggestion = (
                    "Retry the experiment. The built-in scikit-learn trainer cannot "
                    "resume mid-fit; a saved artifact, when present, remains usable."
                )
            self.update_state(
                record,
                "failed",
                message="Interrupted",
                error=f"Interrupted. {message}",
                suggested_action=suggestion,
                technical_details="Recovered on application startup from an active state.",
            )
            self.append_log(record, message)
            recovered.append(record)
        return recovered

    def delete(self, record: dict[str, Any], *, confirmed: bool = False) -> None:
        if not confirmed:
            raise ExperimentError("Deleting an experiment requires confirmation.")
        directory = self._dir_for(str(record.get("id")))
        if directory == self.root or not is_within(directory, self.root):
            raise ExperimentError("Refusing to delete outside the experiments folder.")
        shutil.rmtree(directory)
        self._logger.info("Deleted experiment %s", record.get("id"))

    def compare(self, records: Iterable[dict[str, Any]]) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        selected = list(records)
        for key in (
            "algorithm",
            "dataset_name",
            "task_type",
            "test_size",
            "cv_folds",
            "random_state",
            "provider",
        ):
            values = []
            for record in selected:
                config = record.get("config") or {}
                values.append(str(config.get(key) or "—"))
            rows.append({"label": key.replace("_", " ").title(), "values": values})
        hyperparameters: set[str] = set()
        for record in selected:
            hyperparameters.update((record.get("config") or {}).get("hyperparameters") or {})
        for name in sorted(hyperparameters):
            rows.append(
                {
                    "label": name,
                    "values": [
                        str(
                            ((record.get("config") or {}).get("hyperparameters") or {}).get(
                                name, "—"
                            )
                        )
                        for record in selected
                    ],
                }
            )
        metric_names = (
            "accuracy",
            "f1",
            "roc_auc",
            "precision",
            "recall",
            "r2",
            "rmse",
            "mae",
        )
        for name in metric_names:
            values = []
            for record in selected:
                value = (record.get("metrics") or {}).get(name)
                values.append("—" if value is None else f"{float(value):.4f}")
            if any(value != "—" for value in values):
                rows.append({"label": name, "values": values})
        rows.append(
            {
                "label": "Duration",
                "values": [
                    _format_duration(record.get("duration_seconds")) for record in selected
                ],
            }
        )
        rows.append(
            {
                "label": "Status",
                "values": [str(record.get("state_label") or record.get("state")) for record in selected],
            }
        )
        return {
            "names": [str(record.get("name") or record.get("id")) for record in selected],
            "rows": rows,
        }


def _format_duration(seconds: Any) -> str:
    try:
        total = int(float(seconds or 0))
    except (TypeError, ValueError):
        return "—"
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def primary_metric(record: dict[str, Any]) -> tuple[str, float | None]:
    """Pick the headline metric the same way the web workbench does."""
    metrics = record.get("metrics") or {}
    task = str((record.get("config") or {}).get("task_type") or "")
    preferred = (
        ("accuracy", "f1", "r2", "rmse")
        if task != "regression"
        else ("r2", "rmse", "mae", "accuracy")
    )
    for name in preferred:
        value = metrics.get(name)
        if value is not None:
            try:
                return name, float(value)
            except (TypeError, ValueError):
                continue
    return "", None


def display_status(record: dict[str, Any]) -> str:
    state = str(record.get("state") or "unknown")
    return STATE_LABELS.get(state, state.title())
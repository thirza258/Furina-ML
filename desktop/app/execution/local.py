"""Local execution provider.

A single background worker consumes a FIFO queue, so two CPU-heavy fits never
compete for the machine and the Qt event loop is never involved. Job state is
persisted after every transition; the process can disappear without warning
and the next launch still knows what was running.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

from app.core.events import TOPIC_JOB, TOPIC_LOG, EventBus
from app.core.shared import shared_core_available
from app.execution.base import (
    ACTIVE_STATES,
    ExecutionError,
    ExecutionProvider,
    TrainingRequest,
    friendly_exception,
)
from app.local.trainer import LocalTrainer, TrainingCancelled, training_traceback
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectError, ProjectStore

TrainerFactory = Callable[..., LocalTrainer]


class LocalExecutionProvider(ExecutionProvider):
    kind = "local"
    label = "This computer"

    def __init__(
        self,
        workspace: Path | str,
        *,
        project_store: ProjectStore | None = None,
        events: EventBus | None = None,
        trainer_factory: TrainerFactory | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.projects = project_store or ProjectStore(self.workspace)
        self.events = events or EventBus()
        self._logger = logging.getLogger("furina.execution.local")
        self._trainer_factory = trainer_factory or self._default_trainer
        self._queue: deque[dict[str, Any]] = deque()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._cancel_events: dict[str, threading.Event] = {}
        self._stores: dict[str, ExperimentStore] = {}
        self._worker: threading.Thread | None = None
        self._stopping = False

    # -- interface -----------------------------------------------------------
    def submit_training(self, request: TrainingRequest) -> str:
        if not shared_core_available():
            raise ExecutionError(
                "The local Furina ML engine is not installed.",
                suggestion=(
                    "Install the desktop requirements (pip install -r desktop/requirements.txt) "
                    "or use a remote Furina-ML server."
                ),
            )
        try:
            project = self.projects.get(request.project_id)
        except ProjectError as exc:
            raise ExecutionError(str(exc)) from exc
        store = ExperimentStore(project)
        record = store.create(
            name=request.name,
            config=request.to_dict(),
            dataset_id=request.dataset_id,
            dataset_name=request.dataset_name,
            dataset_file=request.dataset_file,
            dataset_rows=request.dataset_rows,
            provider="local",
        )
        job_id = str(record["id"])
        item = {
            "record": record,
            "store": store,
            "request": request,
            "project_root": project.root,
        }
        with self._condition:
            self._stores[job_id] = store
            self._cancel_events[job_id] = threading.Event()
            self._queue.append(item)
            self._ensure_worker_locked()
            self._condition.notify_all()
        store.append_log(record, "Queued for local execution.")
        self._publish(record, "Queued for local execution.")
        return job_id

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancel_events.get(job_id)
            if event is None:
                store = self._find_store(job_id)
                if store is None:
                    return False
                try:
                    record = store.get(job_id)
                except Exception:  # noqa: BLE001
                    return False
                if str(record.get("state")) not in ACTIVE_STATES:
                    return False
                event = threading.Event()
                self._cancel_events[job_id] = event
            event.set()
            store = self._stores.get(job_id) or self._find_store(job_id)
            if store is not None:
                try:
                    record = store.get(job_id)
                    record["cancel_requested"] = True
                    store.save(record)
                    store.append_log(
                        record,
                        "Cancellation requested. A fit already in progress stops at the "
                        "next safe checkpoint.",
                    )
                    self._publish(record, "Cancellation requested")
                except Exception:  # noqa: BLE001
                    pass
        return True

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        store = self._find_store(job_id)
        if store is None:
            return None
        try:
            return store.get(job_id)
        except Exception:  # noqa: BLE001
            return None

    def get_logs(self, job_id: str, limit: int = 2000) -> str:
        store = self._find_store(job_id)
        if store is None:
            return ""
        try:
            return store.read_log(store.get(job_id), limit=limit)
        except Exception:  # noqa: BLE001
            return ""

    def get_metrics(self, job_id: str) -> dict[str, Any]:
        record = self.get_status(job_id)
        return dict((record or {}).get("metrics") or {})

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def shutdown(self) -> None:
        with self._condition:
            self._stopping = True
            for event in self._cancel_events.values():
                event.set()
            self._condition.notify_all()
            worker = self._worker
        if worker and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)

    # -- worker --------------------------------------------------------------
    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._run_loop, name="furina-local-trainer", daemon=True
            )
            self._worker.start()

    def _run_loop(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait(timeout=0.5)
                if self._stopping and not self._queue:
                    return
                item = self._queue.popleft()
            try:
                self._execute(item)
            except Exception:  # noqa: BLE001 - never kill the worker thread
                self._logger.exception("Unhandled error in local training worker")

    def _default_trainer(self, **kwargs: Any) -> LocalTrainer:
        return LocalTrainer(**kwargs)

    def _execute(self, item: dict[str, Any]) -> None:
        record = item["record"]
        store: ExperimentStore = item["store"]
        request: TrainingRequest = item["request"]
        job_id = str(record["id"])
        cancel_event = self._cancel_events.get(job_id) or threading.Event()

        def should_cancel() -> bool:
            return cancel_event.is_set()

        if should_cancel():
            store.update_state(
                record,
                "cancelled",
                message="Cancelled before training started",
                error="The job was cancelled while queued.",
            )
            store.append_log(record, "Cancelled while queued; nothing was trained.")
            self._publish(record, "Cancelled", notify="cancelled")
            return

        def progress(state: str, value: float, message: str) -> None:
            store.update_state(record, state, message=message, progress=value)
            self._publish(record, message)

        def log(line: str) -> None:
            store.append_log(record, line)
            self.events.publish(TOPIC_LOG, {"job_id": job_id, "line": line})

        progress("preparing", 3, "Preparing the training job")
        store.append_log(record, "Starting local training.")
        store.append_log(record, f"Dataset: {request.dataset_name or request.dataset_file}")

        trainer = self._trainer_factory(
            project_root=item["project_root"],
            progress=progress,
            log=log,
            should_cancel=should_cancel,
        )
        try:
            outcome = trainer.run(
                request, experiment_dir=store.experiment_dir(record)
            )
        except TrainingCancelled:
            store.update_state(
                record,
                "cancelled",
                message="Cancelled before the model was fitted",
                error="The job was cancelled.",
                suggested_action="Adjust the configuration and start a new experiment.",
            )
            store.append_log(record, "Cancelled before fitting; no artifact was written.")
            self._publish(record, "Cancelled", notify="cancelled")
            return
        except ExecutionError as exc:
            self._fail(record, store, exc.message, exc.suggestion, exc.details)
            return
        except Exception as exc:  # noqa: BLE001 - last line of defence
            friendly = friendly_exception(exc)
            self._fail(
                record,
                store,
                friendly.message,
                friendly.suggestion,
                training_traceback(exc),
            )
            return
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)

        fields = {
            "metrics": outcome.metrics,
            "train_metrics": outcome.train_metrics,
            "task_type": outcome.task_type,
            "algorithm_label": outcome.algorithm_label,
            "classes": outcome.classes,
            "confusion_matrix": outcome.confusion_matrix,
            "per_class": outcome.per_class,
            "feature_importance": outcome.feature_importance,
            "permutation_importance": outcome.permutation_importance,
            "input_schema": outcome.input_schema,
            "warnings": outcome.warnings,
            "artifact_file": Path(outcome.artifact_path).name if outcome.artifact_path else "",
            "report_file": Path(outcome.report_path).name if outcome.report_path else "",
            "checkpoint": "Final model artifact saved."
            if outcome.artifact_path
            else "",
            "duration_seconds": outcome.duration_seconds,
        }
        if outcome.cancelled:
            store.update_state(
                record,
                "cancelled",
                message="Cancelled after the checkpoint was saved",
                progress=100,
                **fields,
            )
            store.append_log(record, "Cancellation completed safely; the artifact is usable.")
            self._publish(record, "Cancelled", notify="cancelled")
            return
        store.update_state(
            record,
            "completed",
            message="Training completed",
            progress=100,
            **fields,
        )
        store.append_log(record, "Training completed successfully.")
        self._publish(record, "Training completed", notify="completed")
        self._logger.info("Local job %s completed in %.1fs", job_id, outcome.duration_seconds)

    def _fail(
        self,
        record: dict[str, Any],
        store: ExperimentStore,
        message: str,
        suggestion: str,
        details: str,
    ) -> None:
        store.update_state(
            record,
            "failed",
            message="Training failed",
            error=message,
            suggested_action=suggestion,
            technical_details=details[-8000:],
        )
        store.append_log(record, f"ERROR: {message}")
        self._publish(record, "Training failed", notify="failed")
        self._logger.warning("Local job %s failed: %s", record.get("id"), message)

    def _publish(self, record: dict[str, Any], message: str, *, notify: str = "") -> None:
        self.events.publish(
            TOPIC_JOB,
            {
                "job_id": record.get("id"),
                "project_id": record.get("project_id"),
                "state": record.get("state"),
                "message": message,
                "progress": record.get("progress"),
                "name": record.get("name"),
                "notify": notify,
            },
        )

    def _find_store(self, job_id: str) -> ExperimentStore | None:
        with self._lock:
            cached = self._stores.get(job_id)
        if cached is not None:
            return cached
        for project in self.projects.list():
            store = ExperimentStore(project)
            if (store.root / str(job_id) / "experiment.json").is_file():
                with self._lock:
                    self._stores[job_id] = store
                return store
        return None
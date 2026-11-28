"""Remote execution against an existing Furina-ML deployment.

Training uses the legacy ``/api/train/`` endpoint because it is the stable
contract the shipping workbench already relies on. The desktop uploads a local
dataset when needed, then records the returned run id and metrics locally so
the experiment remains usable offline.

The legacy endpoint fits inside the HTTP request, so a remote fit cannot be
interrupted mid-training. :meth:`RemoteExecutionProvider.cancel` reports that
honestly instead of pretending otherwise.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

from app.api.client import ApiClient, ApiError
from app.core.config import ServerConfig
from app.core.events import TOPIC_JOB, EventBus
from app.core.paths import is_within
from app.core.secrets import SecureStore
from app.execution.base import (
    ExecutionError,
    ExecutionProvider,
    TrainingRequest,
)
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectError, ProjectStore

ClientFactory = Callable[..., ApiClient]


class RemoteExecutionProvider(ExecutionProvider):
    kind = "remote"

    def __init__(
        self,
        workspace: Path | str,
        server: ServerConfig,
        secrets: SecureStore,
        *,
        project_store: ProjectStore | None = None,
        events: EventBus | None = None,
        client_factory: ClientFactory | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.server = server
        self.secrets = secrets
        self.projects = project_store or ProjectStore(self.workspace)
        self.events = events or EventBus()
        self._client_factory = client_factory or ApiClient
        self._stores: dict[str, ExperimentStore] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._logger = logging.getLogger("furina.execution.remote")
        self.label = f"Remote · {server.name}"

    # -- client --------------------------------------------------------------
    def client(self) -> ApiClient:
        token = ""
        password = ""
        if self.server.auth_mode == "token":
            token = self.secrets.get(self.server.token_key()) or ""
            if not token:
                raise ExecutionError(
                    f"No API token is saved for {self.server.name}.",
                    suggestion="Open Settings → Servers and enter the token again.",
                )
        elif self.server.auth_mode == "password":
            password = self.secrets.get(self.server.password_key()) or ""
            if not password:
                raise ExecutionError(
                    f"No password is saved for {self.server.name}.",
                    suggestion="Open Settings → Servers and sign in again.",
                )
        return self._client_factory(
            self.server.base_url,
            token=token,
            username=self.server.username,
            password=password,
            verify_tls=self.server.verify_tls,
            allow_insecure_http=self.server.allow_insecure_http,
        )

    def test_connection(self) -> dict[str, Any]:
        try:
            return self.client().test_connection()
        except ApiError as exc:
            raise ExecutionError(
                exc.message, suggestion=exc.suggestion, details=exc.details
            ) from exc

    # -- interface -----------------------------------------------------------
    def submit_training(self, request: TrainingRequest) -> str:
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
            provider="remote",
            server_id=self.server.id,
            server_name=self.server.name,
        )
        job_id = str(record["id"])
        item = {
            "record": record,
            "store": store,
            "request": request,
            "project_root": project.root,
        }
        with self._lock:
            self._stores[job_id] = store
            self._cancel[job_id] = threading.Event()
            thread = threading.Thread(
                target=self._run,
                args=(item,),
                name=f"furina-remote-{job_id[-4:]}",
                daemon=True,
            )
            self._threads[job_id] = thread
        store.append_log(record, f"Queued for {self.server.name}.")
        self._publish(record, "Queued for remote execution")
        thread.start()
        return job_id

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancel.get(job_id)
        if event is None:
            return False
        event.set()
        store = self._find_store(job_id)
        if store is not None:
            try:
                record = store.get(job_id)
                record["cancel_requested"] = True
                store.save(record)
                store.append_log(
                    record,
                    "Cancellation requested. The remote server's synchronous training "
                    "request cannot be interrupted from the desktop.",
                )
            except Exception:  # noqa: BLE001
                pass
        return False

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

    def download_artifact(self, job_id: str, destination: Path) -> Path | None:
        store = self._find_store(job_id)
        if store is None:
            raise ExecutionError("That remote job is no longer tracked locally.")
        record = store.get(job_id)
        run_id = str(record.get("remote_run_id") or "")
        if not run_id:
            raise ExecutionError(
                "This remote experiment has no server run id yet.",
                suggestion="Wait for the remote training request to finish.",
            )
        try:
            return self.client().download_model(run_id, destination)
        except ApiError as exc:
            raise ExecutionError(
                exc.message, suggestion=exc.suggestion, details=exc.details
            ) from exc

    def can_cancel(self) -> bool:
        return False

    def shutdown(self) -> None:
        with self._lock:
            for event in self._cancel.values():
                event.set()

    # -- internals -----------------------------------------------------------
    def _run(self, item: dict[str, Any]) -> None:
        record = item["record"]
        store: ExperimentStore = item["store"]
        request: TrainingRequest = item["request"]
        job_id = str(record["id"])
        try:
            client = self.client()
            client.authenticate()
        except (ExecutionError, ApiError) as exc:
            self._fail(store, record, _message(exc), _suggestion(exc), _details(exc))
            return
        self._state(store, record, "preparing", 4, f"Connecting to {self.server.name}")
        try:
            health = client.health()
            store.append_log(
                record,
                f"Connected to {self.server.name} ({health.get('version') or 'Furina-ML'}).",
            )
        except ApiError as exc:
            self._fail(store, record, exc.message, exc.suggestion, exc.details)
            return

        remote_dataset_id = request.remote_dataset_id
        dataset_path = Path(request.dataset_file).expanduser()
        if not remote_dataset_id:
            if not dataset_path.is_file():
                self._fail(
                    store,
                    record,
                    "The local dataset file could not be found for upload.",
                    "Re-import the dataset and retry.",
                    str(dataset_path),
                )
                return
            if not is_within(dataset_path, item["project_root"]):
                self._fail(
                    store,
                    record,
                    "The dataset path is outside the project.",
                    "Re-import the dataset and retry.",
                    str(dataset_path),
                )
                return
            self._state(
                store,
                record,
                "downloading",
                10,
                "Uploading the dataset to the remote server",
            )
            store.append_log(
                record, f"Uploading {dataset_path.name} ({request.dataset_rows:,} rows)."
            )
            try:
                uploaded = client.upload_dataset(
                    dataset_path, name=request.dataset_name or dataset_path.stem
                )
                remote_dataset_id = str(uploaded.get("id"))
                # Persist it so Retry does not re-upload the same file.
                request.remote_dataset_id = remote_dataset_id
                config = dict(record.get("config") or {})
                config["remote_dataset_id"] = remote_dataset_id
                record["config"] = config
                store.save(record)
                store.append_log(record, f"Uploaded dataset id {remote_dataset_id}.")
            except ApiError as exc:
                self._fail(store, record, exc.message, exc.suggestion, exc.details)
                return

        self._state(store, record, "training", 30, "Training on the remote server")
        payload = {
            "dataset_id": remote_dataset_id,
            "target_column": request.target_column,
            "feature_columns": list(request.feature_columns),
            "algorithm": request.algorithm,
            "task_type": request.task_type or "auto",
            "test_size": float(request.test_size),
            "random_state": int(request.random_state),
            "hyperparameters": dict(request.hyperparameters or {}),
            "stratify": True,
            "scale_features": bool(request.scale_features),
            "cv_folds": int(request.cv_folds) if int(request.cv_folds or 0) >= 2 else None,
            "name": request.name,
        }
        store.append_log(record, f"Submitted training request for algorithm {request.algorithm}.")
        started = time.perf_counter()
        try:
            response = client.train(payload)
        except ApiError as exc:
            if self._cancel.get(job_id) is not None and self._cancel[job_id].is_set():
                self._state(
                    store,
                    record,
                    "cancelled",
                    message="Remote request ended after cancellation",
                    error=(
                        "The desktop could not interrupt the server-side fit; the request "
                        "was cancelled locally."
                    ),
                )
                return
            self._fail(store, record, exc.message, exc.suggestion, exc.details)
            return

        duration = round(time.perf_counter() - started, 2)
        run_id = str(response.get("id") or "")
        fields = {
            "remote_run_id": run_id,
            "metrics": response.get("metrics") or {},
            "train_metrics": response.get("train_metrics") or {},
            "task_type": response.get("task_type") or request.task_type,
            "algorithm_label": response.get("algorithm_label") or request.algorithm,
            "classes": response.get("classes") or [],
            "confusion_matrix": response.get("confusion_matrix"),
            "per_class": response.get("per_class"),
            "feature_importance": response.get("feature_importance"),
            "permutation_importance": response.get("permutation_importance"),
            "input_schema": response.get("input_schema") or [],
            "warnings": response.get("warnings") or [],
            "duration_seconds": duration,
            "checkpoint": "Remote run completed; the model remains on the server until downloaded.",
        }
        store.append_log(record, f"Remote training completed (run {run_id or 'unknown'}).")
        self._state(store, record, "saving", 90, "Downloading the model artifact")
        if run_id:
            destination = store.artifact_path(record)
            try:
                client.download_model(run_id, destination)
                fields["artifact_file"] = destination.name
                store.append_log(record, "Downloaded the model artifact.")
                report_path = store.report_path(record)
                try:
                    client.download_report(run_id, report_path)
                    fields["report_file"] = report_path.name
                except ApiError:
                    store.append_log(record, "The server did not provide a Markdown report.")
            except ApiError as exc:
                fields["warnings"] = list(fields["warnings"]) + [
                    f"The model artifact could not be downloaded: {exc.message}"
                ]
                store.append_log(
                    record,
                    "The training succeeded but the artifact download failed. "
                    "Use Download model in the experiment view to retry.",
                )
        self._state(store, record, "completed", 100, "Remote training completed", **fields)
        self._publish(record, "Remote training completed", notify="completed")
        self._logger.info("Remote job %s completed (%s)", job_id, run_id)

    def _state(
        self,
        store: ExperimentStore,
        record: dict[str, Any],
        state: str,
        progress: float,
        message: str,
        **fields: Any,
    ) -> None:
        if fields:
            store.update_state(record, state, message=message, progress=progress, **fields)
        else:
            store.update_state(record, state, message=message, progress=progress)
        store.append_log(record, message)
        self._publish(record, message)

    def _fail(
        self,
        store: ExperimentStore,
        record: dict[str, Any],
        message: str,
        suggestion: str,
        details: str,
    ) -> None:
        store.update_state(
            record,
            "failed",
            message="Remote training failed",
            error=message,
            suggested_action=suggestion,
            technical_details=details[-8000:],
        )
        store.append_log(record, f"ERROR: {message}")
        self._publish(record, "Remote training failed", notify="failed")
        self._logger.warning("Remote job %s failed: %s", record.get("id"), message)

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
                "server": self.server.name,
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


def _message(exc: BaseException) -> str:
    return str(getattr(exc, "message", exc))


def _suggestion(exc: BaseException) -> str:
    return str(getattr(exc, "suggestion", ""))


def _details(exc: BaseException) -> str:
    return str(getattr(exc, "details", ""))


def recover_remote_jobs(projects: ProjectStore) -> list[dict[str, Any]]:
    """Close remote records a previous process left running.

    The HTTP request that was fitting the model died with the old process, so
    the only honest action is to mark the experiment interrupted and let the
    user retry. The trained model may still exist on the server and can be
    found in the server's run list.
    """
    recovered: list[dict[str, Any]] = []
    for project in projects.list():
        store = ExperimentStore(project)
        for record in store.active():
            if str(record.get("provider")) != "remote":
                continue
            store.update_state(
                record,
                "failed",
                message="Interrupted",
                error="The desktop closed while this remote request was in flight.",
                suggested_action=(
                    "Retry the experiment, or check the server's run list for a run "
                    "that completed before the connection was lost."
                ),
                technical_details="Recovered on application startup.",
            )
            store.append_log(record, "Remote request was interrupted by application shutdown.")
            recovered.append(record)
    return recovered
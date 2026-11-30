"""Application context shared by every page.

Keeps the config, stores and providers in one place so pages stay thin. This
module deliberately does not import Qt: the bootstrap tests exercise it
headlessly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import AppConfig, ServerConfig, default_config_path
from app.core.events import EventBus
from app.core.logging import log_event, setup_logging
from app.core.paths import app_data_dir, ensure_dir
from app.core.secrets import SecureStore
from app.core.shared import ensure_shared_core_on_path
from app.execution.local import LocalExecutionProvider
from app.execution.remote import RemoteExecutionProvider, recover_remote_jobs
from app.local.jupyter import LocalJupyter
from app.services.artifacts import ArtifactService
from app.services.datasets import DatasetService
from app.services.experiments import ExperimentStore
from app.services.models import ModelService
from app.services.projects import Project, ProjectError, ProjectStore


@dataclass
class AppContext:
    config: AppConfig
    config_path: Path
    secrets: SecureStore
    events: EventBus
    projects: ProjectStore
    local_provider: LocalExecutionProvider | None
    active_project: Project | None = None
    recovery_notices: list[dict[str, Any]] = field(default_factory=list)
    _remote_providers: dict[str, RemoteExecutionProvider] = field(default_factory=dict)
    _jupyter: LocalJupyter | None = None

    # -- construction --------------------------------------------------------
    @classmethod
    def build(cls, config: AppConfig | None = None) -> "AppContext":
        setup_logging((config or AppConfig.load()).log_level)
        loaded = config or AppConfig.load()
        loaded.ensure_directories()
        ensure_shared_core_on_path()
        events = EventBus()
        secrets = SecureStore(app_data_dir())
        projects = ProjectStore(loaded.workspace_path)
        # Training always runs on this computer by default; the platform mode only
        # decides whether remote servers are offered as an extra choice.
        local_provider = LocalExecutionProvider(
            loaded.workspace_path, project_store=projects, events=events
        )
        context = cls(
            config=loaded,
            config_path=default_config_path(),
            secrets=secrets,
            events=events,
            projects=projects,
            local_provider=local_provider,
        )
        context._recover()
        if loaded.restore_last_project and loaded.last_project_id:
            try:
                context.active_project = projects.get(loaded.last_project_id)
            except ProjectError:
                context.active_project = None
        return context

    def _recover(self) -> None:
        """Close jobs orphaned by the previous process and surface them."""
        notices: list[dict[str, Any]] = []
        for project in self.projects.list():
            store = ExperimentStore(project)
            for record in store.recover_interrupted():
                notices.append(record)
        notices.extend(recover_remote_jobs(self.projects))
        self.recovery_notices = notices
        if notices:
            log_event(
                "application",
                "recovered_jobs",
                f"Recovered {len(notices)} interrupted job(s) at startup.",
            )

    # -- projects ------------------------------------------------------------
    def set_active_project(self, project: Project | None) -> None:
        self.active_project = project
        self.config.last_project_id = project.id if project else ""
        self.config.save(self.config_path)
        self.events.publish(
            "project.changed",
            {"project_id": project.id if project else "", "name": project.name if project else ""},
        )

    def select_project(self, project_id: str) -> Project:
        project = self.projects.get(project_id)
        self.set_active_project(project)
        return project

    def require_project(self) -> Project:
        if self.active_project is None:
            raise ProjectError("Open or create a project first.")
        return self.active_project

    # -- project-scoped services --------------------------------------------
    def experiment_store(self) -> ExperimentStore:
        return ExperimentStore(self.require_project())

    def dataset_service(self) -> DatasetService:
        return DatasetService(self.require_project())

    def model_service(self) -> ModelService:
        return ModelService(self.require_project())

    def artifact_service(self) -> ArtifactService:
        return ArtifactService(self.require_project())

    # -- providers -----------------------------------------------------------
    def local_allowed(self) -> bool:
        return self.local_provider is not None

    def remote_allowed(self) -> bool:
        return self.config.platform() == "hybrid" and bool(self.config.servers)

    def servers(self) -> list[ServerConfig]:
        return list(self.config.servers) if self.remote_allowed() else []

    def remote_provider(self, server_id: str = "") -> RemoteExecutionProvider:
        server = next(
            (item for item in self.config.servers if item.id == server_id), None
        ) or self.config.active_server()
        if server is None:
            raise ProjectError("No remote Furina-ML server is configured.")
        cached = self._remote_providers.get(server.id)
        if cached is not None:
            cached.server = server
            return cached
        provider = RemoteExecutionProvider(
            self.config.workspace_path,
            server,
            self.secrets,
            project_store=self.projects,
            events=self.events,
        )
        self._remote_providers[server.id] = provider
        return provider

    def provider(self, kind: str, server_id: str = ""):
        """The provider that runs a training job. Remote only when the mode allows it."""
        if kind == "remote":
            if not self.remote_allowed():
                # A retried or replayed remote job must not leave this computer once
                # the user has switched to local-only training.
                raise ProjectError(
                    "Remote training is off: Settings → Platform is set to “This computer "
                    "only”. Choose “This computer” in Run on, or switch the platform to "
                    "“This computer + remote servers”."
                )
            return self.remote_provider(server_id)
        if self.local_provider is None:
            raise ProjectError("The local training engine is not running.")
        return self.local_provider

    # -- notebooks -----------------------------------------------------------
    def jupyter(self) -> LocalJupyter:
        """The private local Jupyter server for this workspace (started on demand)."""
        workspace = self.config.workspace_path
        if self._jupyter is not None and self._jupyter.workspace != workspace:
            self._jupyter.stop()
            self._jupyter = None
        if self._jupyter is None:
            self._jupyter = LocalJupyter(workspace)
        return self._jupyter

    # -- config --------------------------------------------------------------
    def save_config(self) -> None:
        self.config.save(self.config_path)
        self.events.publish("config.changed", self.config.to_dict())

    def reload_servers(self) -> None:
        self._remote_providers.clear()
        self.events.publish("server.changed", {})

    def shutdown(self) -> None:
        if self._jupyter is not None:
            try:
                self._jupyter.stop()
            except Exception:  # noqa: BLE001 - quitting must not fail on a stuck server
                logging.getLogger("furina.application").exception(
                    "The local Jupyter server did not stop cleanly."
                )
        if self.local_provider is not None:
            self.local_provider.shutdown()
        for provider in self._remote_providers.values():
            provider.shutdown()
        try:
            self.config.save(self.config_path)
        except OSError:
            logging.getLogger("furina.application").warning(
                "The configuration could not be saved while shutting down."
            )


def build_context(config_path: Path | None = None) -> AppContext:
    config = AppConfig.load(config_path)
    return AppContext.build(config)
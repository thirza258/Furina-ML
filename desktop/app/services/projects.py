"""Workspace project management.

A project is a directory with a declarative ``project.yaml`` and the standard
layout the PRD describes. The store never follows a manifest to a directory
outside the workspace, and creates every directory eagerly so a worker cannot
race the first write.
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.jsonutil import utc_now
from app.core.paths import ensure_dir, is_within, slugify

try:  # PyYAML is a desktop requirement, but import lazily for clear errors.
    import yaml
except ImportError:  # pragma: no cover - exercised only in broken installs
    yaml = None  # type: ignore

PROJECT_TYPES = (
    ("classical", "Classical ML"),
    ("deep-learning", "Deep Learning"),
    ("nlp", "NLP"),
    ("computer-vision", "Computer Vision"),
    ("llm", "LLM"),
    ("multimodal", "Multimodal"),
)
PROJECT_TYPE_LABELS = dict(PROJECT_TYPES)
MANIFEST_NAME = "project.yaml"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}$")
_PROJECT_DIRS = ("datasets", "experiments", "models", "artifacts", "logs", "outputs", "notebooks")


class ProjectError(Exception):
    """A user-facing project problem."""


def _require_yaml() -> Any:
    if yaml is None:
        raise ProjectError(
            "PyYAML is not installed, so project.yaml files cannot be read. "
            "Reinstall Furina-ML Desktop or run: pip install -r desktop/requirements.txt"
        )
    return yaml


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Project:
    id: str
    name: str
    directory: str
    description: str = ""
    project_type: str = "classical"
    training_backend: str = "scikit-learn"
    default_dataset: str = ""
    default_model: str = ""
    created_at: str = field(default_factory=_timestamp)
    updated_at: str = field(default_factory=_timestamp)

    @property
    def root(self) -> Path:
        return Path(self.directory)

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def notebooks_dir(self) -> Path:
        return self.root / "notebooks"

    @property
    def type_label(self) -> str:
        return PROJECT_TYPE_LABELS.get(self.project_type, self.project_type)

    def ensure_layout(self) -> None:
        for name in _PROJECT_DIRS:
            ensure_dir(self.root / name)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "apiVersion": "furina-ml/v1",
            "kind": "Project",
            "metadata": {
                "id": self.id,
                "name": self.name,
                "description": self.description,
                "projectType": self.project_type,
                "createdAt": self.created_at,
                "updatedAt": self.updated_at,
            },
            "spec": {
                "trainingBackend": self.training_backend,
                "defaultDataset": self.default_dataset,
                "defaultModel": self.default_model,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "directory": self.directory,
            "description": self.description,
            "project_type": self.project_type,
            "project_type_label": self.type_label,
            "training_backend": self.training_backend,
            "default_dataset": self.default_dataset,
            "default_model": self.default_model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_manifest(cls, payload: Any, directory: Path) -> "Project":
        if not isinstance(payload, dict):
            raise ProjectError(f"{directory / MANIFEST_NAME} is not a project manifest.")
        metadata = payload.get("metadata") or {}
        spec = payload.get("spec") or {}
        if not isinstance(metadata, dict) or not isinstance(spec, dict):
            raise ProjectError(f"{directory / MANIFEST_NAME} has an invalid structure.")
        project_id = str(metadata.get("id") or directory.name)
        name = str(metadata.get("name") or directory.name)
        if not _ID_RE.match(project_id):
            raise ProjectError(f"{directory / MANIFEST_NAME} has an invalid project id.")
        return cls(
            id=project_id,
            name=name,
            directory=str(directory.resolve()),
            description=str(metadata.get("description") or ""),
            project_type=str(metadata.get("projectType") or "classical"),
            training_backend=str(spec.get("trainingBackend") or "scikit-learn"),
            default_dataset=str(spec.get("defaultDataset") or ""),
            default_model=str(spec.get("defaultModel") or ""),
            created_at=str(metadata.get("createdAt") or _timestamp()),
            updated_at=str(metadata.get("updatedAt") or _timestamp()),
        )


class ProjectStore:
    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.root = ensure_dir(self.workspace / "projects")
        self._lock = threading.RLock()
        self._logger = logging.getLogger("furina.projects")

    def _directory_for(self, project_id: str) -> Path:
        if not _ID_RE.match(str(project_id or "")):
            raise ProjectError("That project id is not valid.")
        candidate = (self.root / project_id).resolve()
        if not is_within(candidate, self.root):
            raise ProjectError("That project directory is outside the workspace.")
        return candidate

    def create(
        self,
        name: str,
        *,
        description: str = "",
        project_type: str = "classical",
        training_backend: str = "scikit-learn",
        default_dataset: str = "",
        default_model: str = "",
    ) -> Project:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ProjectError("Give the project a name.")
        if len(clean_name) > 80:
            raise ProjectError("Project names must be 80 characters or fewer.")
        if project_type not in PROJECT_TYPE_LABELS:
            raise ProjectError("Choose a project type from the list.")
        slug = slugify(clean_name)
        with self._lock:
            project_id = f"{slug}-{uuid.uuid4().hex[:8]}"
            directory = ensure_dir(self.root / project_id)
            if any(directory.iterdir()):
                raise ProjectError("That project directory is not empty. Try another name.")
            project = Project(
                id=project_id,
                name=clean_name,
                directory=str(directory.resolve()),
                description=str(description or "").strip(),
                project_type=project_type,
                training_backend=training_backend,
                default_dataset=default_dataset,
                default_model=default_model,
            )
            project.ensure_layout()
            self.save(project)
            self._logger.info("Created project %s", project.id)
            return project

    def save(self, project: Project) -> Project:
        project.updated_at = _timestamp()
        manifest = project.root / MANIFEST_NAME
        payload = project.to_manifest()
        temp = manifest.with_name(f".{manifest.name}.tmp")
        temp.write_text(
            _require_yaml().safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        temp.replace(manifest)
        return project

    def load(self, directory: Path | str) -> Project:
        target = Path(directory).resolve()
        manifest = target / MANIFEST_NAME
        if not is_within(target, self.root):
            raise ProjectError("That project is outside the workspace.")
        if not manifest.is_file():
            raise ProjectError(f"No {MANIFEST_NAME} was found in {target}.")
        try:
            payload = _require_yaml().safe_load(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, Exception) as exc:  # yaml.YAMLError included
            raise ProjectError(f"{manifest} could not be read: {exc}") from exc
        return Project.from_manifest(payload, target)

    def get(self, project_id: str) -> Project:
        directory = self._directory_for(project_id)
        if not directory.is_dir():
            raise ProjectError("That project no longer exists.")
        return self.load(directory)

    def list(self) -> list[Project]:
        projects: list[Project] = []
        with self._lock:
            for directory in sorted(self.root.iterdir(), key=lambda item: item.name):
                if not directory.is_dir() or not (directory / MANIFEST_NAME).is_file():
                    continue
                try:
                    projects.append(self.load(directory))
                except ProjectError as exc:
                    self._logger.warning("Skipping project %s: %s", directory, exc)
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return projects

    def rename(self, project: Project, name: str, description: str | None = None) -> Project:
        clean = str(name or "").strip()
        if not clean:
            raise ProjectError("Give the project a name.")
        project.name = clean
        if description is not None:
            project.description = str(description).strip()
        return self.save(project)

    def delete(self, project: Project, *, confirmed: bool = False) -> Path:
        """Move the project to the workspace trash. Never deletes recursively."""
        if not confirmed:
            raise ProjectError("Deleting a project requires confirmation.")
        source = project.root.resolve()
        if not is_within(source, self.root) or source == self.root:
            raise ProjectError("Refusing to delete a directory outside the projects folder.")
        trash = ensure_dir(self.workspace / ".trash")
        target = trash / f"{project.id}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        shutil.move(str(source), str(target))
        self._logger.info("Moved project %s to trash", project.id)
        return target


def load_manifest_file(path: Path) -> dict[str, Any]:
    """Read a project manifest without needing a ProjectStore."""
    try:
        raw = _require_yaml().safe_load(Path(path).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}
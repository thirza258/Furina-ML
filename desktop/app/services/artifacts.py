"""Artifact browsing, compression and guarded deletion.

Only files inside the active project are ever listed or removed. Datasets and
the project manifest are marked protected; the artifact manager never offers a
delete action that would orphan a project.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.jsonutil import utc_now
from app.core.paths import ensure_dir, human_size, is_within
from app.services.projects import Project

CATEGORY_DIRS = (
    ("models", "Models"),
    ("experiments", "Experiments"),
    ("artifacts", "Artifacts"),
    ("outputs", "Outputs"),
    ("logs", "Logs"),
    ("notebooks", "Notebooks"),
)


class ArtifactError(Exception):
    """A user-facing artifact problem."""


@dataclass
class ArtifactEntry:
    path: Path
    category: str
    is_dir: bool
    size_bytes: int
    modified: float
    protected: bool = False

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def size_label(self) -> str:
        return "—" if self.is_dir else human_size(self.size_bytes)

    @property
    def modified_label(self) -> str:
        try:
            return datetime.fromtimestamp(self.modified).strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError):
            return "—"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "name": self.name,
            "category": self.category,
            "is_dir": self.is_dir,
            "size_bytes": self.size_bytes,
            "size_label": self.size_label,
            "modified": self.modified,
            "modified_label": self.modified_label,
            "protected": self.protected,
        }


class ArtifactService:
    def __init__(self, project: Project) -> None:
        self.project = project

    def scan(self) -> list[ArtifactEntry]:
        entries: list[ArtifactEntry] = []
        for folder, label in CATEGORY_DIRS:
            directory = self.project.root / folder
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if not path.is_file():
                    continue
                if path.name in ("project.yaml", "dataset.json") or "datasets" in path.parts:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append(
                    ArtifactEntry(
                        path=path,
                        category=label,
                        is_dir=False,
                        size_bytes=stat.st_size,
                        modified=stat.st_mtime,
                        protected=False,
                    )
                )
        entries.sort(key=lambda item: item.modified, reverse=True)
        return entries

    def _validate(self, path: Path | str) -> Path:
        candidate = Path(path).expanduser().resolve()
        root = self.project.root.resolve()
        if not is_within(candidate, root) or candidate == root:
            raise ArtifactError("That path is outside the active project.")
        if candidate.name == "project.yaml" or "datasets" in candidate.parts:
            raise ArtifactError("Datasets and project manifests are protected.")
        return candidate

    def export(self, path: Path | str, destination: Path | str) -> Path:
        source = self._validate(path)
        target = Path(destination).expanduser()
        if target.is_dir():
            target = target / source.name
        ensure_dir(target.parent)
        if source.is_dir():
            if target.exists():
                raise ArtifactError("The destination already exists.")
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
        return target

    def compress(self, path: Path | str, destination: Path | str | None = None) -> Path:
        source = self._validate(path)
        target = (
            Path(destination).expanduser()
            if destination
            else source.with_suffix(source.suffix + ".zip")
        )
        ensure_dir(target.parent)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            if source.is_dir():
                for item in source.rglob("*"):
                    if item.is_file():
                        archive.write(item, item.relative_to(source.parent))
            else:
                archive.write(source, source.name)
        return target

    def delete(self, path: Path | str, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise ArtifactError("Deleting an artifact requires confirmation.")
        target = self._validate(path)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)

    def write_report(self, name: str, content: str) -> Path:
        directory = ensure_dir(self.project.artifacts_dir / "reports")
        stamp = utc_now().replace(":", "").replace("-", "")
        path = directory / f"{name}-{stamp}.md"
        path.write_text(content, encoding="utf-8")
        return path
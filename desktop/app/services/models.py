"""Model catalog: registered artifacts plus completed experiment models.

Registration copies an experiment's joblib file into the project's ``models/``
folder with a sidecar JSON card. Importing an external artifact validates it
with the shared loader first, so a random pickle never enters the catalog.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from app.core import shared
from app.core.jsonutil import read_json, utc_now, write_json
from app.core.paths import ensure_dir, human_size, is_within, safe_filename, slugify
from app.services.experiments import ExperimentStore
from app.services.projects import Project

CARD_NAME = "model.json"
SUPPORTED_MODEL_SUFFIXES = {".joblib", ".pkl", ".pickle"}


class ModelError(Exception):
    """A user-facing model problem."""


def _load_artifact(path: Path) -> Any:
    try:
        trainer = shared.import_shared("trainer")
        return trainer.load_artifact(str(path))
    except Exception as exc:  # noqa: BLE001 - any load failure is user facing
        raise ModelError(
            f"That file is not a readable Furina ML model: {exc}"
        ) from exc


def artifact_card(artifact: Any, *, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "algorithm": str(getattr(artifact, "algorithm", "") or ""),
        "task_type": str(getattr(artifact, "task_type", "") or ""),
        "target_column": str(getattr(artifact, "target_column", "") or ""),
        "feature_columns": list(getattr(artifact, "feature_columns", []) or []),
        "classes": list(getattr(artifact, "classes", []) or []),
        "sklearn_version": str(getattr(artifact, "sklearn_version", "") or ""),
        "created_at": str(getattr(artifact, "created_at", "") or ""),
        "input_schema": list(getattr(artifact, "input_schema", []) or []),
        "metrics": dict(metrics or {}),
    }


class ModelService:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.root = ensure_dir(project.models_dir)
        self._logger = logging.getLogger("furina.models")

    def list(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        models.extend(self._registered())
        models.extend(self._experiment_models())
        models.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return models

    def _registered(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.joblib")):
            card_path = path.with_suffix(".json")
            card = read_json(card_path, {}) or {}
            if not isinstance(card, dict):
                card = {}
            result.append(
                {
                    "id": f"registered:{path.stem}",
                    "name": str(card.get("name") or path.stem),
                    "source": "registered",
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "size_label": human_size(path.stat().st_size),
                    "created_at": str(card.get("registered_at") or utc_now()),
                    **{
                        key: card.get(key)
                        for key in (
                            "algorithm",
                            "task_type",
                            "target_column",
                            "feature_columns",
                            "classes",
                            "sklearn_version",
                            "metrics",
                            "experiment_id",
                        )
                        if key in card
                    },
                }
            )
        return result

    def _experiment_models(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        store = ExperimentStore(self.project)
        for record in store.list():
            artifact = store.artifact_path(record)
            if not artifact.is_file():
                continue
            result.append(
                {
                    "id": f"experiment:{record['id']}",
                    "name": str(record.get("name") or record["id"]),
                    "source": "experiment",
                    "path": str(artifact),
                    "size_bytes": artifact.stat().st_size,
                    "size_label": human_size(artifact.stat().st_size),
                    "created_at": str(record.get("created_at") or ""),
                    "algorithm": (record.get("config") or {}).get("algorithm", ""),
                    "task_type": record.get("task_type")
                    or (record.get("config") or {}).get("task_type", ""),
                    "target_column": (record.get("config") or {}).get("target_column", ""),
                    "feature_columns": (record.get("config") or {}).get("feature_columns", []),
                    "classes": record.get("classes") or [],
                    "metrics": record.get("metrics") or {},
                    "experiment_id": record.get("id"),
                    "state": record.get("state"),
                }
            )
        return result

    def register_experiment(self, record: dict[str, Any], *, name: str = "") -> dict[str, Any]:
        store = ExperimentStore(self.project)
        source = store.artifact_path(record)
        if not source.is_file():
            raise ModelError(
                "This experiment does not have a saved model artifact yet. "
                "Train it to completion before registering it."
            )
        artifact = _load_artifact(source)
        display = str(name or record.get("name") or record["id"]).strip()
        stem = f"{slugify(display, fallback='model')}-{record['id'][-4:]}-{uuid.uuid4().hex[:4]}"
        target = self.root / f"{stem}.joblib"
        shutil.copy2(source, target)
        card = artifact_card(artifact, metrics=record.get("metrics") or {})
        card.update(
            {
                "name": display,
                "registered_at": utc_now(),
                "experiment_id": record.get("id"),
                "source": "experiment",
                "size_bytes": target.stat().st_size,
            }
        )
        write_json(target.with_suffix(".json"), card)
        self._logger.info("Registered model %s from %s", target.name, record.get("id"))
        return self._entry_for(target, card)

    def import_model(self, source: Path | str, *, name: str = "") -> dict[str, Any]:
        path = Path(source).expanduser()
        if not path.is_file():
            raise ModelError("Choose an existing model file.")
        if path.suffix.lower() not in SUPPORTED_MODEL_SUFFIXES:
            raise ModelError("Models must be .joblib, .pkl or .pickle files.")
        artifact = _load_artifact(path)
        display = str(name or path.stem).strip()
        stem = f"{slugify(display, fallback='model')}-{uuid.uuid4().hex[:6]}"
        target = self.root / f"{stem}.joblib"
        shutil.copy2(path, target)
        card = artifact_card(artifact)
        card.update(
            {
                "name": display,
                "registered_at": utc_now(),
                "source": "imported",
                "imported_from": str(path.resolve()),
                "size_bytes": target.stat().st_size,
            }
        )
        write_json(target.with_suffix(".json"), card)
        return self._entry_for(target, card)

    def _entry_for(self, path: Path, card: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"registered:{path.stem}",
            "name": str(card.get("name") or path.stem),
            "source": "registered",
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "size_label": human_size(path.stat().st_size),
            "created_at": str(card.get("registered_at") or utc_now()),
            **{
                key: card.get(key)
                for key in (
                    "algorithm",
                    "task_type",
                    "target_column",
                    "feature_columns",
                    "classes",
                    "sklearn_version",
                    "metrics",
                    "experiment_id",
                )
                if key in card
            },
        }

    def get(self, model_id: str) -> dict[str, Any]:
        for model in self.list():
            if model["id"] == model_id:
                return model
        raise ModelError("That model is no longer in the project.")

    def delete(self, model: dict[str, Any], *, confirmed: bool = False) -> None:
        if not confirmed:
            raise ModelError("Deleting a model requires confirmation.")
        if model.get("source") != "registered":
            raise ModelError(
                "Experiment models are deleted with their experiment. "
                "Register it first if you want an independent copy."
            )
        path = Path(model["path"]).resolve()
        if not is_within(path, self.root):
            raise ModelError("Refusing to delete a model outside the project's models folder.")
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        self._logger.info("Deleted model %s", path.name)

    def export(self, model: dict[str, Any], destination: Path | str) -> Path:
        source = Path(model["path"])
        target = Path(destination).expanduser()
        if target.is_dir():
            target = target / safe_filename(source.name)
        ensure_dir(target.parent)
        shutil.copy2(source, target)
        return target

    def details(self, model: dict[str, Any]) -> dict[str, Any]:
        artifact = _load_artifact(Path(model["path"]))
        return artifact_card(artifact, metrics=model.get("metrics") or {})
"""Inference over a saved model with user-supplied row values."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core import shared
from app.core.jsonutil import jsonable


class InferenceError(Exception):
    pass


def predict_rows(
    artifact_path: Path | str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    try:
        trainer = shared.import_shared("trainer")
        artifact = trainer.load_artifact(str(artifact_path))
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(f"The saved model could not be loaded: {exc}") from exc
    try:
        predict = shared.import_shared("predict")
        return jsonable(predict.predict(artifact, rows))
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(str(exc)) from exc


def model_input_schema(artifact_path: Path | str) -> dict[str, Any]:
    try:
        trainer = shared.import_shared("trainer")
        artifact = trainer.load_artifact(str(artifact_path))
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(f"The saved model could not be loaded: {exc}") from exc
    return jsonable(
        {
            "algorithm": getattr(artifact, "algorithm", ""),
            "task_type": getattr(artifact, "task_type", ""),
            "target_column": getattr(artifact, "target_column", ""),
            "feature_columns": list(getattr(artifact, "feature_columns", [])),
            "classes": list(getattr(artifact, "classes", []) or []),
            "input_schema": list(getattr(artifact, "input_schema", []) or []),
        }
    )
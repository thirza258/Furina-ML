"""Evaluate a saved model against a local dataset.

Uses the shared metrics implementation for the headline numbers, plus
scikit-learn's classification report and the held-out prediction sample the
evaluation page displays. No fit happens here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core import shared
from app.core.jsonutil import jsonable
from app.services.datasets import DatasetError, read_frame


class EvaluationError(Exception):
    pass


def _encode_labels(values: Any, classes: list[str], label_encoder: Any) -> Any:
    import numpy as np

    if label_encoder is not None:
        try:
            return np.asarray(label_encoder.transform(values))
        except Exception:  # noqa: BLE001 - fall through to string mapping
            pass
    mapping = {str(label): index for index, label in enumerate(classes)}
    encoded = []
    for value in values:
        encoded.append(mapping.get(str(value), -1))
    return np.asarray(encoded)


def evaluate(
    artifact_path: Path | str,
    dataset_path: Path | str,
    *,
    target_column: str = "",
    limit_samples: int = 20,
) -> dict[str, Any]:
    try:
        trainer = shared.import_shared("trainer")
        artifact = trainer.load_artifact(str(artifact_path))
    except Exception as exc:  # noqa: BLE001
        raise EvaluationError(f"The saved model could not be loaded: {exc}") from exc

    try:
        frame = read_frame(Path(dataset_path))
    except DatasetError as exc:
        raise EvaluationError(str(exc)) from exc

    target = target_column or str(getattr(artifact, "target_column", "") or "")
    if not target or target not in frame.columns:
        raise EvaluationError(
            f"The evaluation dataset does not contain the target column '{target}'. "
            "Choose the dataset used for training, or one with the same target column."
        )
    features = [str(column) for column in getattr(artifact, "feature_columns", [])]
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise EvaluationError(
            "The evaluation dataset is missing feature column(s): "
            + ", ".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
            + ". Use a dataset with the same schema as the training data."
        )

    usable = frame[frame[target].notna()].reset_index(drop=True)
    if usable.empty:
        raise EvaluationError("Every row in the evaluation dataset is missing the target.")
    X = usable.loc[:, features]
    y_raw = usable[target]
    try:
        pipeline = artifact.pipeline
        predictions = pipeline.predict(X)
    except Exception as exc:  # noqa: BLE001
        raise EvaluationError(
            f"The model could not score the evaluation dataset: {exc}"
        ) from exc

    task = str(getattr(artifact, "task_type", ""))
    classes = [str(label) for label in (getattr(artifact, "classes", None) or [])]
    probabilities = None
    try:
        probabilities = pipeline.predict_proba(X)
    except Exception:  # noqa: BLE001 - not every estimator supports probabilities
        probabilities = None

    result: dict[str, Any] = {
        "task_type": task,
        "target_column": target,
        "feature_columns": features,
        "rows": int(len(usable)),
        "metrics": {},
        "train_metrics": {},
        "classes": classes,
        "confusion_matrix": None,
        "per_class": None,
        "classification_report": "",
        "prediction_sample": [],
        "warnings": [],
    }

    if task == "classification":
        import numpy as np

        y_codes = _encode_labels(
            y_raw.to_numpy(), classes, getattr(artifact, "label_encoder", None)
        )
        raw_predictions = np.asarray(predictions)
        # The shared trainer always fits on label-encoded targets, so pipeline
        # output is already a class code. Fall back to label mapping only for a
        # model loaded from an unusual external artifact.
        if raw_predictions.dtype.kind in "iu":
            pred_codes = raw_predictions.astype(int)
        else:
            pred_codes = _encode_labels(
                raw_predictions, classes, getattr(artifact, "label_encoder", None)
            )
        pred_codes = np.asarray(pred_codes)
        pred_codes = np.where(
            (pred_codes >= 0) & (pred_codes < len(classes)), pred_codes, -1
        )
        mask = (y_codes >= 0) & (pred_codes >= 0)
        if not bool(mask.all()):
            result["warnings"].append(
                f"{int((~mask).sum())} row(s) had labels the model has never seen and were ignored."
            )
        y_codes, pred_codes = y_codes[mask], pred_codes[mask]
        if probabilities is not None and len(probabilities) == len(mask):
            probabilities = probabilities[mask]
        labels = list(range(len(classes)))
        result["metrics"] = jsonable(
            trainer.classification_metrics(y_codes, pred_codes, probabilities, labels)
        )
        try:
            from sklearn.metrics import classification_report, confusion_matrix
            from sklearn.metrics import precision_recall_fscore_support

            matrix = confusion_matrix(y_codes, pred_codes, labels=labels)
            result["confusion_matrix"] = {
                "labels": classes,
                "matrix": [[int(cell) for cell in row] for row in matrix],
            }
            result["classification_report"] = classification_report(
                y_codes,
                pred_codes,
                labels=labels,
                target_names=classes,
                zero_division=0,
            )
            precision, recall, f1, support = precision_recall_fscore_support(
                y_codes, pred_codes, labels=labels, average=None, zero_division=0
            )
            result["per_class"] = [
                {
                    "label": classes[index],
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index in range(len(classes))
            ]
        except Exception as exc:  # noqa: BLE001
            result["warnings"].append(f"Detailed classification diagnostics failed: {exc}")
        decode = getattr(artifact, "label_encoder", None)
        for position in range(min(limit_samples, len(usable))):
            predicted = predictions[position]
            if decode is not None:
                try:
                    predicted = decode.inverse_transform([predicted])[0]
                except Exception:  # noqa: BLE001
                    pass
            sample = {
                "actual": str(y_raw.iloc[position]),
                "predicted": str(predicted),
                "correct": str(y_raw.iloc[position]) == str(predicted),
            }
            if probabilities is not None and position < len(probabilities):
                best = int(probabilities[position].argmax())
                sample["confidence"] = float(probabilities[position][best])
                if best < len(classes):
                    sample["predicted"] = classes[best]
            result["prediction_sample"].append(sample)
    else:
        import numpy as np

        try:
            y_numeric = np.asarray(y_raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise EvaluationError(
                "The target column is not numeric, so a regression model cannot be evaluated."
            ) from exc
        result["metrics"] = jsonable(
            trainer.regression_metrics(y_numeric, np.asarray(predictions, dtype=float))
        )
        for position in range(min(limit_samples, len(usable))):
            try:
                actual = float(y_raw.iloc[position])
                predicted = float(predictions[position])
            except (TypeError, ValueError):
                continue
            result["prediction_sample"].append(
                {
                    "actual": actual,
                    "predicted": predicted,
                    "error": predicted - actual,
                }
            )
        try:
            import numpy as np
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            result["classification_report"] = (
                f"R2: {r2_score(y_numeric, np.asarray(predictions, dtype=float)):.4f}\n"
                f"MAE: {mean_absolute_error(y_numeric, np.asarray(predictions, dtype=float)):.4f}\n"
                f"RMSE: {mean_squared_error(y_numeric, np.asarray(predictions, dtype=float)) ** 0.5:.4f}"
            )
        except Exception:  # noqa: BLE001
            pass
    return jsonable(result)
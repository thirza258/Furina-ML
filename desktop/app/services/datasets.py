"""Local dataset import, profiling and splitting.

The desktop's shared engine is tabular (pandas/scikit-learn), so CSV, TSV,
JSON, JSONL, Parquet and newline-delimited text are supported directly.
Image/audio corpora are recognised but rejected with a pointer to the notebook
workbench rather than pretending they can be trained here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.core.jsonutil import jsonable, read_json, utc_now, write_json
from app.core.paths import ensure_dir, human_size, is_within, safe_filename, slugify
from app.services.projects import Project

TABULAR_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".parquet", ".txt"}
UNSUPPORTED_MEDIA = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".bmp": "image",
    ".gif": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".mp4": "video",
    ".avi": "video",
    ".mov": "video",
}
_SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,100}$")
_METADATA = "dataset.json"
_PROFILE_VERSION = 1


class DatasetError(Exception):
    """A user-facing dataset problem."""


@dataclass
class DatasetRecord:
    id: str
    name: str
    file_name: str
    format: str
    size_bytes: int
    created_at: str
    directory: str
    sha256: str = ""
    source: str = ""
    target: str = ""
    profiled: bool = False
    profile: dict[str, Any] | None = None
    profile_error: str = ""
    splits: list[dict[str, Any]] | None = None

    @property
    def path(self) -> Path:
        return Path(self.directory) / self.file_name

    @property
    def dataset_dir(self) -> Path:
        return Path(self.directory)

    @property
    def rows(self) -> int:
        return int((self.profile or {}).get("rows") or 0)

    @property
    def columns(self) -> list[dict[str, Any]]:
        columns = (self.profile or {}).get("columns")
        return list(columns or [])

    @property
    def size_label(self) -> str:
        return human_size(self.size_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "file_name": self.file_name,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "size_label": self.size_label,
            "created_at": self.created_at,
            "directory": str(self.directory),
            "sha256": self.sha256,
            "source": self.source,
            "target": self.target,
            "profiled": self.profiled,
            "profile": self.profile,
            "profile_error": self.profile_error,
            "splits": self.splits or [],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "DatasetRecord":
        if not isinstance(data, dict):
            raise DatasetError("The dataset manifest is not valid.")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or "dataset"),
            file_name=str(data.get("file_name") or ""),
            format=str(data.get("format") or "csv"),
            size_bytes=int(data.get("size_bytes") or 0),
            created_at=str(data.get("created_at") or utc_now()),
            directory=str(data.get("directory") or ""),
            sha256=str(data.get("sha256") or ""),
            source=str(data.get("source") or ""),
            target=str(data.get("target") or ""),
            profiled=bool(data.get("profiled")),
            profile=data.get("profile") if isinstance(data.get("profile"), dict) else None,
            profile_error=str(data.get("profile_error") or ""),
            splits=list(data.get("splits") or []),
        )


def _frame_reader():
    """Lazy pandas import with a readable dependency error."""
    try:
        import pandas as pd  # type: ignore
        return pd
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise DatasetError(
            "pandas is not installed, so datasets cannot be inspected. "
            "Reinstall Furina-ML Desktop or run: pip install -r desktop/requirements.txt"
        ) from exc


def _format_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return "csv"
    if suffix == ".parquet":
        return "parquet"
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".txt":
        return "text"
    return suffix.lstrip(".") or "unknown"


def read_frame(path: Path) -> Any:
    """Read a supported dataset into a pandas DataFrame."""
    pd = _frame_reader()
    suffix = Path(path).suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if suffix in (".jsonl", ".ndjson"):
            return pd.read_json(path, lines=True)
        if suffix == ".json":
            try:
                return pd.read_json(path)
            except ValueError:
                return pd.read_json(path, lines=True)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".txt":
            lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
            return pd.DataFrame({"text": lines})
    except DatasetError:
        raise
    except Exception as exc:  # noqa: BLE001 - pandas raises many shapes of error
        raise DatasetError(
            f"The dataset file could not be read: {exc}. Check that it is a valid "
            f"{_format_for(Path(path)).upper()} file with a header row."
        ) from exc
    raise DatasetError(
        f"{suffix or 'That file type'} cannot be read by the built-in tabular engine. "
        "Use CSV, TSV, JSON, JSONL or Parquet."
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fallback_profile(frame: Any) -> dict[str, Any]:
    """Profiling without core.ml (used only when the shared core is missing)."""
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(frame.columns):
        series = frame.iloc[:, index]
        missing = int(series.isna().sum())
        unique = int(series.nunique(dropna=True))
        kind = "numeric" if getattr(series.dtype, "kind", "") in "iuf" else "categorical"
        columns.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "kind": kind,
                "missing": missing,
                "missing_pct": round(missing / len(frame) * 100, 2) if len(frame) else 0.0,
                "unique": unique,
                "sample_values": [str(value) for value in series.dropna().unique()[:5]],
                "suitable_as_target": unique <= 50,
                "suggested_task": "classification" if unique <= 50 else "regression",
            }
        )
    return {
        "rows": int(len(frame)),
        "columns": columns,
        "duplicate_rows": int(frame.duplicated().sum()),
        "memory_bytes": int(frame.memory_usage(deep=True).sum()),
    }


def profile_frame(frame: Any, *, target: str = "") -> dict[str, Any]:
    """Profile a DataFrame, preferring the shared core implementation."""
    try:
        from app.core import shared

        profiling = shared.import_shared("profiling")
        profile = {
            "rows": int(len(frame)),
            "profile_version": _PROFILE_VERSION,
            "columns": profiling.profile_dataframe(frame),
            "duplicate_rows": int(frame.duplicated().sum()),
            "memory_bytes": int(frame.memory_usage(deep=True).sum()),
        }
    except Exception:  # noqa: BLE001 - a profiling fallback is better than none
        profile = _fallback_profile(frame)
    profile["class_distribution"] = class_distribution(frame, target)
    return jsonable(profile)


def class_distribution(frame: Any, target: str = "") -> list[dict[str, Any]]:
    if not target or target not in getattr(frame, "columns", []):
        return []
    series = frame[target].dropna()
    counts = series.astype(str).value_counts().head(30)
    total = int(counts.sum())
    return [
        {
            "value": str(label),
            "count": int(count),
            "percent": round(100.0 * count / total, 2) if total else 0.0,
        }
        for label, count in counts.items()
    ]


def preview_frame(frame: Any, limit: int = 20) -> dict[str, Any]:
    limit = max(0, min(int(limit), 200))
    headers = [str(column) for column in frame.columns]
    rows: list[list[Any]] = []
    for record in frame.head(limit).itertuples(index=False, name=None):
        row: list[Any] = []
        for cell in record:
            if cell is None or (isinstance(cell, float) and cell != cell):
                row.append(None)
            else:
                text = str(cell)
                row.append(text if len(text) <= 200 else text[:197] + "...")
        rows.append(row)
    return {"headers": headers, "rows": rows}


class DatasetService:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.root = ensure_dir(project.datasets_dir)
        self._lock = threading.RLock()
        self._logger = logging.getLogger("furina.datasets")

    def _dir_for(self, dataset_id: str) -> Path:
        if not _SAFE_ID.match(str(dataset_id or "")):
            raise DatasetError("That dataset id is not valid.")
        candidate = (self.root / dataset_id).resolve()
        if not is_within(candidate, self.root):
            raise DatasetError("That dataset directory is outside the project.")
        return candidate

    def import_file(
        self,
        source: Path | str,
        *,
        name: str = "",
        copy: bool = True,
        profile: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> DatasetRecord:
        source_path = Path(source).expanduser()
        if not source_path.exists() or not source_path.is_file():
            raise DatasetError("Choose an existing dataset file.")
        suffix = source_path.suffix.lower()
        if suffix in UNSUPPORTED_MEDIA:
            raise DatasetError(
                f"{UNSUPPORTED_MEDIA[suffix].title()} datasets are not supported by the "
                "built-in tabular trainer. Image, audio and video workflows run in the "
                "notebook workbench or a remote Furina-ML deployment."
            )
        if suffix not in TABULAR_SUFFIXES:
            raise DatasetError(
                f"{suffix or 'This file type'} is not a supported dataset format. "
                "Use CSV, TSV, JSON, JSONL, Parquet or newline-delimited text."
            )
        display_name = str(name or source_path.stem).strip() or source_path.stem
        if len(display_name) > 120:
            raise DatasetError("Dataset names must be 120 characters or fewer.")
        dataset_id = f"{slugify(display_name, fallback='dataset')}-{uuid.uuid4().hex[:8]}"
        with self._lock:
            directory = ensure_dir(self._dir_for(dataset_id))
            target = directory / safe_filename(source_path.name, fallback=f"dataset{suffix}")
            if progress:
                progress("Copying dataset into the project…")
            if copy:
                shutil.copy2(source_path, target)
            else:
                try:
                    target.hardlink_to(source_path)
                except (OSError, AttributeError):
                    shutil.copy2(source_path, target)
            if progress:
                progress("Fingerprinting dataset…")
            record = DatasetRecord(
                id=dataset_id,
                name=display_name,
                file_name=target.name,
                format=_format_for(target),
                size_bytes=target.stat().st_size,
                created_at=utc_now(),
                directory=str(directory.resolve()),
                sha256=_sha256(target),
                source=str(source_path.resolve()),
            )
            if profile:
                if progress:
                    progress("Profiling columns…")
                try:
                    self.profile(record)
                except DatasetError as exc:
                    record.profile_error = str(exc)
                    self._logger.warning("Import profile failed for %s: %s", record.id, exc)
            self._save(record)
            return record

    def _save(self, record: DatasetRecord) -> DatasetRecord:
        write_json(Path(record.directory) / _METADATA, record.to_dict())
        return record

    def list(self) -> list[DatasetRecord]:
        records: list[DatasetRecord] = []
        if not self.root.exists():
            return records
        for directory in sorted(self.root.iterdir(), key=lambda item: item.name):
            if not directory.is_dir():
                continue
            try:
                record = self.get(directory.name)
                records.append(record)
            except DatasetError:
                continue
        records.sort(key=lambda item: item.created_at, reverse=True)
        return records

    def get(self, dataset_id: str) -> DatasetRecord:
        directory = self._dir_for(dataset_id)
        payload = read_json(directory / _METADATA)
        if not isinstance(payload, dict):
            raise DatasetError("That dataset's metadata could not be read.")
        record = DatasetRecord.from_dict(payload)
        record.directory = str(directory.resolve())
        if not record.file_name or not is_within(record.path, directory):
            raise DatasetError("That dataset's file is missing or outside its directory.")
        if not record.path.is_file():
            raise DatasetError(
                f"The dataset file '{record.file_name}' is missing. Import the dataset again."
            )
        record.size_bytes = record.path.stat().st_size
        return record

    def frame(self, record: DatasetRecord) -> Any:
        return read_frame(record.path)

    def profile(self, record: DatasetRecord, *, target: str | None = None) -> DatasetRecord:
        if target is not None:
            record.target = str(target)
        frame = self.frame(record)
        record.profile = profile_frame(frame, target=record.target)
        record.profiled = True
        record.profile_error = ""
        record.size_bytes = record.path.stat().st_size
        self._save(record)
        return record

    def set_target(self, record: DatasetRecord, target: str) -> DatasetRecord:
        names = {str(column.get("name")) for column in record.columns}
        if target and target not in names:
            frame = self.frame(record)
            names = {str(column) for column in frame.columns}
        if target and target not in names:
            raise DatasetError(f"Column '{target}' is not in this dataset.")
        record.target = target
        if record.profile is not None:
            frame = self.frame(record)
            record.profile["class_distribution"] = class_distribution(frame, target)
        self._save(record)
        return record

    def statistics(self, record: DatasetRecord, target: str = "") -> dict[str, Any]:
        frame = self.frame(record)
        target = target or record.target
        profile = record.profile or profile_frame(frame, target=target)
        total_cells = max(1, len(frame) * max(1, len(frame.columns)))
        missing = sum(int(column.get("missing") or 0) for column in profile.get("columns", []))
        return jsonable(
            {
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "missing_cells": missing,
                "missing_pct": round(100.0 * missing / total_cells, 2),
                "duplicate_rows": int(frame.duplicated().sum()),
                "memory_bytes": int(frame.memory_usage(deep=True).sum()),
                "class_distribution": class_distribution(frame, target),
                "profile": profile,
            }
        )

    def preview(self, record: DatasetRecord, limit: int = 20) -> dict[str, Any]:
        return preview_frame(self.frame(record), limit=limit)

    def split(
        self,
        record: DatasetRecord,
        *,
        train: float = 0.7,
        validation: float = 0.15,
        test: float = 0.15,
        target: str = "",
        seed: int = 42,
        stratify: bool = True,
    ) -> list[dict[str, Any]]:
        total = float(train) + float(validation) + float(test)
        if total <= 0 or min(train, validation, test) < 0:
            raise DatasetError("Split fractions must be positive and add up to 1.")
        train, validation, test = (train / total, validation / total, test / total)
        frame = self.frame(record).reset_index(drop=True)
        if len(frame) < 3:
            raise DatasetError("At least three rows are needed to create splits.")
        target = target or record.target
        stratify_values = None
        if stratify and target and target in frame.columns:
            counts = frame[target].dropna().value_counts()
            if len(counts) > 1 and int(counts.min()) >= 2:
                stratify_values = frame[target].fillna("__missing__")
        try:
            from sklearn.model_selection import train_test_split
        except ImportError:
            train_test_split = None
        if train_test_split is not None:
            indices = list(range(len(frame)))
            train_idx, remainder = train_test_split(
                indices,
                train_size=train,
                random_state=seed,
                stratify=stratify_values,
            )
            validation_ratio = validation / max(1e-9, validation + test)
            remainder_stratify = (
                stratify_values.iloc[remainder] if stratify_values is not None else None
            )
            validation_idx, test_idx = train_test_split(
                remainder,
                train_size=validation_ratio,
                random_state=seed,
                stratify=remainder_stratify,
            )
        else:
            shuffled_positions = list(range(len(frame)))
            import random

            random.Random(seed).shuffle(shuffled_positions)
            train_end = int(round(len(frame) * train))
            validation_end = train_end + int(round(len(frame) * validation))
            train_idx = shuffled_positions[:train_end]
            validation_idx = shuffled_positions[train_end:validation_end]
            test_idx = shuffled_positions[validation_end:]
        splits_dir = ensure_dir(record.dataset_dir / "splits")
        manifest: list[dict[str, Any]] = []
        for label, positions in (
            ("train", train_idx),
            ("validation", validation_idx),
            ("test", test_idx),
        ):
            if not positions:
                continue
            subset = frame.iloc[list(positions)]
            name = f"{label}.csv"
            path = splits_dir / name
            subset.to_csv(path, index=False)
            manifest.append(
                {
                    "name": label,
                    "file": str(path.relative_to(record.dataset_dir)),
                    "rows": int(len(subset)),
                    "seed": int(seed),
                }
            )
        record.splits = manifest
        record.target = target
        self._save(record)
        return manifest

    def is_referenced(self, record: DatasetRecord) -> list[str]:
        references: list[str] = []
        experiments = self.project.experiments_dir
        if not experiments.is_dir():
            return references
        for directory in experiments.iterdir():
            metadata = directory / "experiment.json"
            if not metadata.is_file():
                continue
            payload = read_json(metadata, {})
            if str(payload.get("dataset_id") or "") == record.id:
                references.append(str(payload.get("name") or directory.name))
        return references

    def delete(self, record: DatasetRecord, *, confirmed: bool = False, force: bool = False) -> None:
        if not confirmed:
            raise DatasetError("Deleting a dataset requires confirmation.")
        references = self.is_referenced(record)
        if references and not force:
            raise DatasetError(
                "This dataset is used by "
                + ", ".join(references[:3])
                + (", …" if len(references) > 3 else "")
                + ". Delete or archive those experiments first."
            )
        directory = self._dir_for(record.id)
        if not is_within(directory, self.root):
            raise DatasetError("Refusing to delete outside the dataset folder.")
        shutil.rmtree(directory)
        self._logger.info("Deleted dataset %s", record.id)


def create_sample_csv(path: Path, rows: int = 200) -> Path:
    """Write a deterministic sample dataset used by the first-run walkthrough."""
    import csv
    import random

    ensure_dir(path.parent)
    random.seed(7)
    classes = ["setosa", "versicolor", "virginica"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
        )
        for index in range(rows):
            label = classes[index % len(classes)]
            writer.writerow(
                [
                    round(random.uniform(4.3, 7.9), 1),
                    round(random.uniform(2.0, 4.4), 1),
                    round(random.uniform(1.0, 6.9), 1),
                    round(random.uniform(0.1, 2.5), 1),
                    label,
                ]
            )
    return path


def describe_dataset(record: DatasetRecord) -> str:
    parts = [record.name, f"{record.rows:,} rows", f"{len(record.columns)} columns"]
    if record.target:
        parts.append(f"target: {record.target}")
    return " · ".join(parts)
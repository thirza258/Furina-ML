"""Import every supported tabular format into one normalized CSV.

The Studio accepts more formats than the ML workbench, but everything
downstream -- profiling, EDA, statistical tests, transformations -- sees the
same normalized UTF-8 CSV. That keeps one reader in the analysis path and puts
all format-specific failure handling in this module.

Security posture:

* the filename is reduced to its basename and never used as a path;
* archives are inspected before extraction, with entry-count, uncompressed
  size and compression-ratio limits (decompression bombs);
* absolute paths, ``..`` entries and symlinks are rejected;
* SQLite is opened read-only and its table names are checked against the
  database's own table list before being interpolated into a query;
* the format is checked by attempting a real parse, not by trusting the
  extension alone.
"""

from __future__ import annotations

import io
import os
import re
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.ml.io import DataError, json_safe, read_csv

#: Extensions the Studio advertises. ``.txt`` is accepted when its delimiter
#: can be sniffed, because exported tables often arrive with that name.
SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".csv",
    ".tsv",
    ".txt",
    ".json",
    ".jsonl",
    ".ndjson",
    ".parquet",
    ".feather",
    ".xlsx",
    ".xls",
    ".sqlite",
    ".db",
    ".zip",
)

TABULAR_EXTENSIONS: tuple[str, ...] = tuple(
    extension for extension in SUPPORTED_EXTENSIONS if extension != ".zip"
)

#: A zip may not expand past this many bytes, regardless of upload ceiling.
MAX_ARCHIVE_BYTES = 1_000_000_000
#: A zip entry may not be more than this multiple of its compressed size.
MAX_COMPRESSION_RATIO = 200
#: Refuse a zip that holds an unreasonable number of entries.
MAX_ARCHIVE_ENTRIES = 500
#: Rows the Studio will materialise in one version. The upload ceiling is the
#: first limit; this is a second one for highly compressed formats.
MAX_ROWS = int(os.environ.get("FURINA_DATASCIENCE_MAX_ROWS") or 1_000_000)
#: Character ceiling on a column name.
MAX_COLUMN_NAME = 120


def _basename(filename: str) -> str:
    """The safe display name of an uploaded file."""
    name = Path(str(filename or "dataset")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:255] or "dataset"


def _extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def _read_bytes(upload: Any) -> bytes:
    if hasattr(upload, "seek"):
        upload.seek(0)
    raw = upload.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return raw


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and remove entirely empty unnamed columns."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataError("That file could not be read as a table.")

    # Drop pandas' index-residue columns, but only when they carry no values.
    keep = []
    for index, column in enumerate(df.columns):
        name = "" if column is None else str(column)
        unnamed = bool(re.match(r"^Unnamed:\s*\d+(_level_\d+)?$", name.strip()))
        if unnamed and bool(df.iloc[:, index].isna().all()):
            continue
        keep.append(index)
    if keep:
        df = df.iloc[:, keep]

    names: list[str] = []
    seen: dict[str, int] = {}
    for index, column in enumerate(df.columns):
        name = "" if column is None else str(column)
        name = re.sub(r"\s+", " ", name).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{index + 1}"
        name = name[:MAX_COLUMN_NAME]
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count:
            suffix = f"_{count + 1}"
            name = f"{name[: MAX_COLUMN_NAME - len(suffix)]}{suffix}"
        names.append(name)
    df = df.copy()
    df.columns = names

    if df.shape[1] == 0:
        raise DataError("The file has no columns that could be read.")
    if df.shape[0] > MAX_ROWS:
        raise DataError(
            f"This dataset has {df.shape[0]:,} rows, above this server's "
            f"{MAX_ROWS:,}-row limit. Filter or sample it before uploading."
        )
    return df.reset_index(drop=True)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Public alias used when a DataFrame arrives from a non-upload source."""
    return _clean_frame(df)


def _read_json(raw: bytes, name: str) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise DataError("That JSON file is empty.")
    attempts = [
        lambda: pd.read_json(io.StringIO(text)),
        lambda: pd.read_json(io.StringIO(text), orient="records"),
        lambda: pd.read_json(io.StringIO(text), lines=True),
    ]
    last: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except (ValueError, TypeError) as exc:
            last = exc
    if name.lower().endswith((".jsonl", ".ndjson")):
        try:
            return pd.read_json(io.StringIO(text), lines=True)
        except ValueError as exc:
            last = exc
    raise DataError(f"That JSON could not be read as a table: {last}")


def _read_excel(raw: bytes, name: str, sheet: str | None) -> pd.DataFrame:
    try:
        return pd.read_excel(
            io.BytesIO(raw), sheet_name=sheet if sheet else 0, engine=None
        )
    except ImportError as exc:  # pragma: no cover - depends on deployment extras
        raise DataError(
            "Excel support is not installed on this server. Upload a CSV, "
            "Parquet or JSON export instead."
        ) from exc
    except (ValueError, OSError) as exc:
        raise DataError(f"That spreadsheet could not be read: {exc}") from exc


def _read_sqlite(raw: bytes, name: str, table: str | None) -> pd.DataFrame:
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as handle:
        handle.write(raw)
        path = handle.name
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            if not tables:
                raise DataError("That SQLite database has no tables.")
            chosen = table or tables[0]
            if chosen not in tables:
                raise DataError(
                    f"Table '{chosen}' is not in this database. "
                    f"Available tables: {', '.join(tables[:20])}."
                )
            quoted = '"' + chosen.replace('"', '""') + '"'
            return pd.read_sql_query(f"SELECT * FROM {quoted}", connection)
        finally:
            connection.close()
    finally:
        try:
            os.unlink(path)
        except OSError:  # pragma: no cover - temp cleanup best effort
            pass


def _read_parquet(raw: bytes, feather: bool) -> pd.DataFrame:
    try:
        if feather:
            return pd.read_feather(io.BytesIO(raw))
        return pd.read_parquet(io.BytesIO(raw))
    except ImportError as exc:  # pragma: no cover - deployment extra
        raise DataError(
            "Parquet/Feather support is not installed on this server."
        ) from exc
    except (ValueError, OSError) as exc:
        raise DataError(f"That columnar file could not be read: {exc}") from exc


def _read_tabular_bytes(raw: bytes, name: str, table: str | None = None) -> pd.DataFrame:
    extension = _extension(name)
    if extension in {".csv", ".txt"}:
        return read_csv(io.BytesIO(raw), delimiter="auto")
    if extension == ".tsv":
        return read_csv(io.BytesIO(raw), delimiter="\t")
    if extension in {".json", ".jsonl", ".ndjson"}:
        return _read_json(raw, name)
    if extension in {".xlsx", ".xls"}:
        return _read_excel(raw, name, table)
    if extension in {".sqlite", ".db"}:
        return _read_sqlite(raw, name, table)
    if extension == ".parquet":
        return _read_parquet(raw, feather=False)
    if extension == ".feather":
        return _read_parquet(raw, feather=True)
    raise DataError(
        f"'{extension or 'no extension'}' is not a supported tabular format. "
        f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
    )


def _safe_zip_member(info: zipfile.ZipInfo) -> None:
    """Reject entries that could escape the extraction directory."""
    name = info.filename
    if name.startswith(("/", "\\")) or ".." in Path(name).parts:
        raise DataError("That archive contains an unsafe path and was refused.")
    mode = (info.external_attr >> 16) & 0o170000
    if mode == 0o120000:
        raise DataError("That archive contains a symbolic link and was refused.")
    if info.flag_bits & 0x1:
        raise DataError("Password-protected archives are not supported.")


def _read_zip(raw: bytes, table: str | None) -> tuple[pd.DataFrame, str]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise DataError("That file is not a valid ZIP archive.") from exc

    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise DataError("That archive contains too many files to inspect safely.")
        total = 0
        candidates: list[zipfile.ZipInfo] = []
        for info in infos:
            _safe_zip_member(info)
            total += max(0, info.file_size)
            if total > MAX_ARCHIVE_BYTES:
                raise DataError("That archive would expand past this server's safety limit.")
            compressed = max(1, info.compress_size)
            if info.file_size / compressed > MAX_COMPRESSION_RATIO:
                raise DataError("That archive's compression ratio is unsafe and was refused.")
            if _extension(info.filename) in TABULAR_EXTENSIONS:
                candidates.append(info)
        if not candidates:
            raise DataError(
                "That archive contains no supported tabular file. "
                f"Supported formats: {', '.join(TABULAR_EXTENSIONS)}."
            )
        chosen = candidates[0]
        if table:
            for candidate in candidates:
                if Path(candidate.filename).name == Path(table).name:
                    chosen = candidate
                    break
        payload = archive.read(chosen)
    frame = _read_tabular_bytes(payload, chosen.filename, table=None)
    return frame, chosen.filename


def ingest_upload(upload: Any, table: str | None = None) -> tuple[pd.DataFrame, str, str, list[str]]:
    """Read an uploaded file into a normalized DataFrame.

    Returns ``(frame, original_filename, format, notes)``.
    """
    name = _basename(getattr(upload, "name", "dataset"))
    extension = _extension(name)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataError(
            f"'{extension or 'no extension'}' is not a supported format. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    raw = _read_bytes(upload)
    if not raw:
        raise DataError("The uploaded file is empty.")
    notes: list[str] = []
    if extension == ".zip":
        frame, inner_name = _read_zip(raw, table)
        notes.append(f"Read '{inner_name}' from the archive.")
        extension = _extension(inner_name)
    else:
        frame = _read_tabular_bytes(raw, name, table)
    frame = _clean_frame(frame)
    return frame, name, extension.lstrip("."), notes


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a normalized frame in the one format versions are stored in."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def write_version(
    dataset: Any,
    df: pd.DataFrame,
    *,
    source_type: str = "upload",
    parent: Any = None,
    recipe: dict | None = None,
    notes: str = "",
    created_by: Any = None,
) -> Any:
    """Create the next immutable ``DatasetVersion`` for ``dataset``.

    Kept here rather than on the model so callers that already hold a frame do
    not import Django model classes just to persist it.
    """
    from django.core.files.base import ContentFile

    from datascience.models import DatasetVersion, content_hash_of
    from datascience.services.profiling import build_profile

    payload = dataframe_to_csv_bytes(df)
    checksum = content_hash_of(payload)
    next_version = (
        DatasetVersion.objects.filter(dataset=dataset).order_by("-version").values_list("version", flat=True).first()
        or 0
    ) + 1

    profile = build_profile(df)
    version = DatasetVersion(
        dataset=dataset,
        version=next_version,
        parent=parent,
        checksum=checksum,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        size_bytes=len(payload),
        schema=profile["column_statistics"],
        source_type=source_type,
        recipe=recipe,
        notes=notes,
        created_by=created_by if getattr(created_by, "is_authenticated", False) else None,
    )
    filename = f"{dataset.pk}-v{next_version}.csv"
    version.file.save(filename, ContentFile(payload), save=False)
    version.save()

    from datascience.models import DataProfile

    DataProfile.objects.update_or_create(
        version=version,
        defaults={
            "column_statistics": profile["column_statistics"],
            "numeric_summary": profile["numeric_summary"],
            "categorical_summary": profile["categorical_summary"],
            "quality_report": profile["quality_report"],
            "sampled_rows": profile["sampled_rows"],
        },
    )
    return version


def preview_payload(version: Any, limit: int = 100) -> dict:
    """A small, JSON-safe page of rows read without loading the whole file."""
    limit = max(1, min(int(limit), 500))
    frame = version.load_preview(limit)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    columns = [str(column) for column in frame.columns]
    rows: list[list[Any]] = []
    for record in frame.itertuples(index=False, name=None):
        rows.append([json_safe(value) for value in record])
    return {
        "columns": columns,
        "rows": rows,
        "limit": limit,
        "returned": len(rows),
        "total_rows": version.row_count,
        "truncated": version.row_count > len(rows),
    }
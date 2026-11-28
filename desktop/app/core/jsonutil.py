"""Small JSON helpers shared by the services, stores and API client."""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(value: Any, _depth: int = 0) -> Any:
    """Best-effort conversion to JSON-safe builtins.

    Mirrors ``core.ml.io.json_safe`` for the shapes the desktop handles, but
    has no third-party imports so it also works before NumPy/pandas load.
    """
    if _depth > 40:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return jsonable(value.value, _depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: jsonable(getattr(value, field.name), _depth + 1)
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {
            str(key): jsonable(item, _depth + 1) for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item, _depth + 1) for item in value]
    # NumPy scalars/arrays expose tolist/item without importing NumPy here.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return jsonable(item(), _depth + 1)
        except Exception:  # noqa: BLE001 - fall through to str
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return jsonable(tolist(), _depth + 1)
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def read_json(path: Path | str, default: Any = None) -> Any:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError):
        return default


def write_json(path: Path | str, data: Any, *, indent: int = 2) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(data), handle, indent=indent, ensure_ascii=False)
        handle.flush()
    temporary.replace(target)
    return target


def dumps(data: Any) -> str:
    return json.dumps(jsonable(data), ensure_ascii=False)
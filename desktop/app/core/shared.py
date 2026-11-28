"""Locate the shared, Django-free Furina ML core.

The desktop app does not copy the trainer, dataset reader or algorithm
registry: it imports the same ``core.ml`` package the Django backend uses.
In a source checkout that package lives in ``backend/``; in a frozen build
PyInstaller collects it into the bundle root, where it is already importable.
"""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec
from pathlib import Path

_BACKEND_HINTS = ("FURINA_BACKEND",)


def _repo_backend() -> Path | None:
    # desktop/app/core/shared.py -> desktop/app/core -> desktop/app -> desktop -> repo
    root = Path(__file__).resolve().parents[3]
    candidate = root / "backend"
    return candidate if (candidate / "core" / "ml").is_dir() else None


def candidate_roots() -> list[Path]:
    roots: list[Path] = []
    for variable in _BACKEND_HINTS:
        value = os.environ.get(variable, "").strip()
        if value:
            roots.append(Path(value).expanduser())
    roots.append(Path(__file__).resolve().parents[3] / "backend")
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        roots.append(Path(frozen))
        roots.append(Path(frozen) / "backend")
        roots.append(Path(sys.executable).resolve().parent / "backend")
    return roots


def ensure_shared_core_on_path() -> Path | None:
    """Make ``import core.ml`` work. Returns the backend root when one was added."""
    try:
        if find_spec("core.ml") is not None:
            return None
    except (ImportError, ValueError):
        pass
    for root in candidate_roots():
        if (root / "core" / "ml").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
            return root
    return None


def shared_core_available() -> bool:
    ensure_shared_core_on_path()
    try:
        return find_spec("core.ml.trainer") is not None
    except (ImportError, ValueError):
        return False


def import_shared(module: str):
    """Import ``core.ml.<module>`` with a readable error when unavailable."""
    ensure_shared_core_on_path()
    try:
        return __import__(f"core.ml.{module}", fromlist=["*"])
    except ImportError as exc:  # pragma: no cover - depends on install layout
        raise RuntimeError(
            "The shared Furina ML engine is not available in this installation. "
            "Reinstall Furina-ML Desktop or run it from a source checkout with "
            "backend/requirements.txt installed."
        ) from exc


def backend_root() -> Path | None:
    ensure_shared_core_on_path()
    try:
        module = __import__("core.ml", fromlist=["__file__"])
    except ImportError:
        return None
    path = getattr(module, "__file__", None)
    if not path:
        return None
    return Path(path).resolve().parent.parent
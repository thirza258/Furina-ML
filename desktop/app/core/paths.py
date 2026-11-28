"""Filesystem locations and path-safety helpers.

Every mutating operation in the desktop app runs through :func:`is_within`
before it touches disk. Training logs, datasets and artifacts are all stored
under the user's workspace, so a bad ``project.yaml`` or a symlink must never
be able to redirect a delete outside it.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

APP_DIR_NAME = "furina-ml"
WORKSPACE_DIR_NAME = "Furina-ML"

_UNSAFE_FILENAME = re.compile(r"[^\w.\- ()\[\]]+", re.UNICODE)
_SLUG_INVALID = re.compile(r"[^a-z0-9]+")


def app_data_dir() -> Path:
    """Per-user directory for config, logs and caches.

    ``FURINA_DESKTOP_HOME`` overrides everything, which is what the test suite
    and portable installs use.
    """
    override = os.environ.get("FURINA_DESKTOP_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")
        return (Path(base) / "Furina-ML").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "Furina-ML").resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return (base / APP_DIR_NAME).resolve()


def default_workspace() -> Path:
    override = os.environ.get("FURINA_WORKSPACE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / WORKSPACE_DIR_NAME).resolve()


def config_path() -> Path:
    return app_data_dir() / "config.json"


def log_dir() -> Path:
    return app_data_dir() / "logs"


def cache_dir() -> Path:
    return app_data_dir() / "cache"


def bundled_root() -> Path | None:
    """Directory PyInstaller unpacked the app into, or ``None`` in development."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    return Path(frozen_root) if frozen_root else None


def resource_path(*parts: str) -> Path:
    """Resolve a bundled resource in both development and frozen builds."""
    frozen = bundled_root()
    if frozen is not None:
        bundled = frozen / "resources"
        if bundled.exists():
            return bundled.joinpath(*parts)
    return Path(__file__).resolve().parents[2] / "resources"


def ensure_dir(path: Path | str) -> Path:
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_within(child: Path | str, parent: Path | str) -> bool:
    """True when *child* resolves inside *parent* (or is *parent* itself).

    Uses ``resolve()`` so ``..`` and symlinks are both neutralised.
    """
    try:
        candidate = Path(child).expanduser().resolve()
        root = Path(parent).expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def require_within(child: Path | str, parent: Path | str, label: str = "path") -> Path:
    """Return *child* resolved, raising ``ValueError`` when it escapes *parent*."""
    candidate = Path(child).expanduser().resolve()
    if not is_within(candidate, parent):
        raise ValueError(f"The {label} must stay inside {Path(parent).resolve()}.")
    return candidate


def slugify(value: str, *, fallback: str = "project") -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_INVALID.sub("-", ascii_text.lower()).strip("-")
    return slug[:60] or fallback


def safe_filename(name: str, *, fallback: str = "file") -> str:
    """Strip directory components and characters Windows rejects."""
    raw = Path(str(name or "")).name.strip() or fallback
    cleaned = _UNSAFE_FILENAME.sub("_", raw).strip(" .")
    return cleaned[:120] or fallback


def human_size(size: int | float | None) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


def human_duration(seconds: float | int | None) -> str:
    total = max(0, int(round(float(seconds or 0))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def disk_usage(path: Path | str) -> tuple[int, int, int]:
    try:
        usage = shutil.disk_usage(str(path))
        return usage.total, usage.used, usage.free
    except OSError:
        return 0, 0, 0
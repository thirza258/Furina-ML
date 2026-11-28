"""Single source of truth for the desktop application version."""

from __future__ import annotations

APP_NAME = "Furina-ML"
APP_DISPLAY_NAME = "Furina-ML Desktop"
APP_VERSION = "1.0.0"
APP_ORGANIZATION = "Furina ML"
APP_DOMAIN = "furina-ml.local"

#: Minimum Python the desktop runtime supports. The shared ``core.ml`` package
#: uses modern typing syntax, and PyQt6 wheels cover 3.10 and newer.
MIN_PYTHON = (3, 10)


def version_tuple(text: str) -> tuple[int, ...]:
    """Parse ``1.2.3`` / ``v1.2.3`` into comparable integers, tolerating junk."""
    cleaned = str(text or "").strip().lstrip("vV")
    parts: list[int] = []
    for chunk in cleaned.split("."):
        digits = "".join(character for character in chunk if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def is_newer(candidate: str, current: str = APP_VERSION) -> bool:
    """True when *candidate* is a newer semantic version than *current*."""
    left = version_tuple(candidate)
    right = version_tuple(current)
    width = max(len(left), len(right), 1)
    return left + (0,) * (width - len(left)) > right + (0,) * (width - len(right))
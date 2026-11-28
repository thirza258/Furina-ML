"""Structured logging for the desktop app.

Five channels are kept apart so a support bundle can be assembled without
mixing a training transcript into the application log:

    application.log, training.log, runtime.log, api.log, gpu.log

Lines are JSON objects with a timestamp, level, channel and message. A filter
redacts credential-like keys and URL userinfo before anything reaches disk.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
import sys
from pathlib import Path
from typing import Any

from app.core.jsonutil import utc_now
from app.core.paths import ensure_dir, log_dir

CHANNELS = ("application", "training", "runtime", "api", "gpu")

_SECRET_KEYS = re.compile(
    r"(pass(word)?|token|secret|api[_-]?key|authorization|credential|cookie)",
    re.IGNORECASE,
)
_URL_USERINFO = re.compile(r"(?P<scheme>[a-zA-Z][\w+.-]*://)[^/@\s]+@")
_BEARER = re.compile(r"(?i)\b(bearer|token)\s+[A-Za-z0-9._~+/=-]{8,}")


def redact(value: Any) -> Any:
    """Recursively replace values whose key looks like a credential."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if _SECRET_KEYS.search(str(key)):
                result[str(key)] = "[redacted]"
            else:
                result[str(key)] = redact(item)
        return result
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        cleaned = _URL_USERINFO.sub(r"\g<scheme>", value)
        return _BEARER.sub(r"\1 [redacted]", cleaned)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": utc_now(),
            "level": record.levelname,
            "channel": getattr(record, "channel", record.name.split(".")[-1]),
            "message": redact(record.getMessage()),
        }
        for key in ("event", "job_id", "project_id", "method", "path", "status"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = redact(value)
        if record.exc_info:
            formatter = logging.Formatter()
            payload["traceback"] = redact(formatter.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


class ChannelFilter(logging.Filter):
    def __init__(self, channel: str) -> None:
        super().__init__()
        self.channel = channel

    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, "channel", "application") == self.channel


def _make_file_handler(path: Path, channel: str, level: int) -> logging.Handler:
    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=8 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.addFilter(ChannelFilter(channel))
    handler.setFormatter(JsonFormatter())
    return handler


_CONFIGURED = False


def setup_logging(level: str = "INFO", directory: Path | None = None) -> Path:
    """Configure file logging once. Safe to call from tests repeatedly."""
    global _CONFIGURED
    target_dir = ensure_dir(directory or log_dir())
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger("furina")
    if not _CONFIGURED:
        root.setLevel(logging.DEBUG)
        root.propagate = False
        for channel in CHANNELS:
            handler = _make_file_handler(
                target_dir / f"{channel}.log", channel, numeric
            )
            root.addHandler(handler)
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.WARNING)
        console.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(console)
        _CONFIGURED = True
    else:
        for handler in root.handlers:
            if isinstance(handler, logging.handlers.RotatingFileHandler):
                handler.setLevel(numeric)
    return target_dir


def channel_logger(channel: str) -> logging.LoggerAdapter:
    """Return a logger whose records carry a channel for the file filters."""
    if channel not in CHANNELS:
        channel = "application"
    return logging.LoggerAdapter(logging.getLogger("furina"), {"channel": channel})


def log_event(channel: str, event: str, message: str = "", **fields: Any) -> None:
    logger = channel_logger(channel)
    safe_fields = redact(fields)
    logger.info(
        message or event,
        extra={"event": event, "channel": channel, **safe_fields},
    )


def tail_lines(path: Path, limit: int = 500) -> list[str]:
    """Read the last *limit* lines without loading a huge log into memory."""
    limit = max(1, int(limit))
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            block = min(size, 256 * 1024)
            handle.seek(-block, 2)
            data = handle.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-limit:]


def log_file(channel: str) -> Path:
    return log_dir() / f"{channel}.log"
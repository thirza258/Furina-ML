"""Application startup: directories, logging, shared core and context.

Kept Qt-free so the whole startup path can be tested headlessly and reused by
a future ``furina`` CLI.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from app.context import AppContext, build_context
from app.core.config import AppConfig
from app.core.logging import log_event, setup_logging
from app.core.paths import app_data_dir, ensure_dir
from app.version import APP_VERSION, MIN_PYTHON


def check_python() -> None:
    if sys.version_info < MIN_PYTHON:
        required = ".".join(str(part) for part in MIN_PYTHON)
        raise SystemExit(
            f"Furina-ML Desktop requires Python {required} or newer "
            f"(this interpreter is {sys.version.split()[0]})."
        )


def prepare_environment() -> Path:
    """Create the app data directory and configure logging before any UI."""
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    directory = ensure_dir(app_data_dir())
    setup_logging()
    log_event(
        "application",
        "startup",
        f"Furina-ML Desktop {APP_VERSION} starting",
        python=sys.version.split()[0],
        platform=sys.platform,
    )
    return directory


def boot(config: AppConfig | None = None) -> AppContext:
    check_python()
    prepare_environment()
    context = build_context() if config is None else AppContext.build(config)
    # A crash or force-quit of an earlier session leaves its Jupyter server and
    # kernels running; shut those down now rather than when the Academy opens.
    try:
        reaped = context.jupyter().reap_orphans()
    except Exception:  # noqa: BLE001 - a stuck old server must not block startup
        logging.getLogger("furina.application").exception("Could not check for orphaned Jupyter servers.")
    else:
        if reaped:
            log_event("application", "jupyter_reaped", f"Shut down {reaped} orphaned Jupyter server(s).")
    log_event(
        "application",
        "context_ready",
        "Application context ready",
        workspace=str(context.config.workspace_path),
        platform=context.config.platform(),
    )
    return context
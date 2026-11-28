"""Small QThread helpers.

Nothing that touches pandas, scikit-learn, the network or the filesystem in a
loop runs on the Qt event loop. A worker exposes plain signals; a page owns its
worker until completion.
"""

from __future__ import annotations

import inspect
import traceback
from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal


def _accepts_progress(function: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("progress")
    if parameter is not None and parameter.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return True
    return any(
        item.kind == inspect.Parameter.VAR_KEYWORD
        for item in signature.parameters.values()
    )


class FunctionWorker(QThread):
    """Run one callable off the UI thread and report its outcome."""

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str, str)
    progressed = pyqtSignal(str)

    def __init__(self, function: Callable[..., Any], *args: Any, parent=None, **kwargs: Any) -> None:
        super().__init__(parent)
        self._function = function
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:  # noqa: D401 - QThread entry point
        kwargs = dict(self._kwargs)
        if "progress" not in kwargs and _accepts_progress(self._function):
            kwargs["progress"] = self.progressed.emit
        try:
            result = self._function(*self._args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            self.failed.emit(str(exc), traceback.format_exc())
            return
        self.succeeded.emit(result)


def start_worker(page, worker: FunctionWorker) -> FunctionWorker:
    """Keep a reference on the page and start the thread."""
    workers = getattr(page, "_workers", None)
    if workers is None:
        workers = []
        page._workers = workers
    workers.append(worker)

    def cleanup() -> None:
        try:
            workers.remove(worker)
        except ValueError:
            pass
        worker.deleteLater()

    worker.finished.connect(cleanup)
    worker.start()
    return worker
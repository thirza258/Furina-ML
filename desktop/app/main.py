"""Furina-ML Desktop entry point.

Run from a checkout with ``python -m desktop.app.main`` (or after installing the
desktop requirements) and ``--smoke-test`` for a headless startup check.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import tempfile
from pathlib import Path

from PyQt6.QtCore import QCoreApplication, QTimer, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from app.bootstrap import boot
from app.core.config import AppConfig
from app.core.logging import log_event
from app.core.paths import app_data_dir
from app.core.secrets import SecureStore
from app.ui.dialogs.first_run import FirstRunWizard
from app.ui.icons import app_icon
from app.ui.main_window import MainWindow
from app.ui.theme import apply_theme
from app.version import APP_DISPLAY_NAME, APP_NAME, APP_ORGANIZATION, APP_VERSION

logger = logging.getLogger("furina.main")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="furina-desktop", description=APP_DISPLAY_NAME)
    parser.add_argument("--version", action="version", version=f"{APP_DISPLAY_NAME} {APP_VERSION}")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Override the workspace directory for this launch only.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Start every page headlessly, then exit. Used by CI.",
    )
    parser.add_argument(
        "--skip-onboarding",
        action="store_true",
        help="Do not show the first-run wizard (advanced/CI use).",
    )
    return parser.parse_args(argv)


def _configure_application(app: QApplication, config: AppConfig) -> None:
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setDesktopFileName("furina-ml-desktop")
    app.setWindowIcon(app_icon())


def _set_windows_app_id() -> None:
    if sys.platform.startswith("win"):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
                "FurinaML.Desktop.1"
            )
        except Exception:  # noqa: BLE001 - cosmetic only
            pass


def _install_excepthook(window: MainWindow | None = None) -> None:
    def hook(exc_type, exc_value, exc_traceback) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.critical(
            "Unhandled exception in the desktop UI",
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        app = QApplication.instance()
        if os.environ.get("FURINA_SMOKE_TEST") == "1":
            print(f"SMOKE TEST FAILURE: {exc_value}", file=sys.stderr)
            if app is not None:
                app.exit(1)
            return
        if app is not None:
            QMessageBox.critical(
                window,
                "Unexpected error",
                f"Furina-ML hit an unexpected error:\n\n{exc_value}\n\n"
                "The application log has the technical details. Training state is "
                "persisted; restart the application and review Experiments.",
            )

    sys.excepthook = hook


def _first_run(config: AppConfig, parent=None) -> AppConfig | None:
    wizard = FirstRunWizard(config, parent)
    if wizard.exec() != QDialog.DialogCode.Accepted:
        return None
    config, token = wizard.apply_to(config)
    if token:
        server = config.active_server()
        if server is not None:
            SecureStore(app_data_dir()).set(server.token_key(), token)
    config.save()
    return config


def _smoke_notebook_view(window: MainWindow) -> None:
    """Opt-in smoke step: open a lesson in the embedded notebook view (needs Qt WebEngine)."""
    from PyQt6.QtCore import QEventLoop

    from app.local.jupyter import templates_root

    root = templates_root()
    lessons = sorted((root / "math-foundations").glob("*.ipynb")) if root is not None else []
    if not lessons:
        raise RuntimeError("No bundled lesson notebook was found for the notebook-view check.")
    window.navigate("academy")
    page = window._pages["academy"]
    page._request(lessons[0])
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(200)
    started = __import__("time").monotonic()

    def check() -> None:
        if page.view.last_load_ok is not None or __import__("time").monotonic() - started > 180:
            loop.quit()

    poll.timeout.connect(check)
    poll.start()
    loop.exec()
    poll.stop()
    if not page.view.last_load_ok:
        raise RuntimeError("The embedded notebook view did not load the lesson.")
    loaded = page.view.current_url()
    # The token travels as a header; a missing header lands on Jupyter's login page.
    if "/notebooks/" not in loaded or "token=" in loaded:
        raise RuntimeError(f"The embedded notebook view ended on {loaded!r}, not the lesson.")
    shot = os.environ.get("FURINA_SMOKE_SCREENSHOT", "")
    if shot:
        loop2 = QEventLoop()
        QTimer.singleShot(6000, loop2.quit)  # let JupyterLab render before the capture
        loop2.exec()
        window.grab().save(shot)
    log_event("application", "smoke_notebook_view", f"Embedded notebook view loaded {lessons[0].name}.")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    _set_windows_app_id()
    # Qt WebEngine (the embedded notebook view) is imported lazily, after the
    # application exists; it needs shared OpenGL contexts set before that.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        # Headless Chromium has no GPU context and crashes without this flag.
        flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
        if "--disable-gpu" not in flags:
            os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{flags} --disable-gpu".strip()
    app = QApplication(sys.argv[:1])
    app.setAttribute(Qt.ApplicationAttribute.AA_DontShowIconsInMenus, False)
    _install_excepthook()

    config = AppConfig.load()
    if args.workspace is not None:
        config.workspace = str(args.workspace.expanduser().resolve())
        config.model_cache = ""
        config.artifact_root = ""
        config.dataset_root = ""
    apply_theme(app, config.theme)
    _configure_application(app, config)

    if args.smoke_test:
        os.environ["FURINA_SMOKE_TEST"] = "1"
        config.onboarding_complete = True
    elif not config.onboarding_complete and not args.skip_onboarding:
        prepared = _first_run(config)
        if prepared is None:
            return 0
        config = prepared
        apply_theme(app, config.theme)
    elif args.skip_onboarding and not config.onboarding_complete:
        config.onboarding_complete = True

    try:
        context = boot(config)
    except Exception as exc:  # noqa: BLE001 - startup must explain itself
        logger.exception("Startup failed")
        QMessageBox.critical(
            None,
            "Furina-ML could not start",
            f"The application could not open its workspace or configuration:\n\n{exc}\n\n"
            "Check that the workspace directory is writable, then launch again.",
        )
        return 1

    window = MainWindow(context)
    _install_excepthook(window)

    def system_theme_changed(*_args) -> None:
        if context.config.theme == "system":
            window.apply_theme_preference("system")

    try:
        app.styleHints().colorSchemeChanged.connect(system_theme_changed)
    except AttributeError:
        pass

    if not args.smoke_test:
        window.show()
        if config.start_minimized and window.notifier.tray is not None:
            window.hide()
        log_event("application", "window_shown", "Main window is ready")
    else:
        window.show()

        def smoke() -> None:
            from app.core import shared
            from app.core.logging import log_event

            if not shared.shared_core_available():
                raise RuntimeError("The bundled shared core.ml package is missing.")
            algorithms = shared.import_shared("registry").list_algorithms()
            log_event(
                "application",
                "smoke_core",
                f"Smoke test loaded the shared core with {len(algorithms)} algorithms.",
            )
            # A miniature fit proves the packaged sklearn/pandas stack and the
            # shared trainer work, not merely that their modules import.
            import pandas as pd

            trainer = shared.import_shared("trainer")
            frame = pd.DataFrame(
                {
                    "x": [index % 4 for index in range(24)],
                    "y": ["a" if index % 2 else "b" for index in range(24)],
                }
            )
            result = trainer.train(
                frame,
                target_column="y",
                feature_columns=["x"],
                algorithm="logistic_regression",
                task_type="classification",
            )
            if not result.get("metrics") or result.get("artifact") is None:
                raise RuntimeError("The packaged trainer did not return a model.")
            with tempfile.TemporaryDirectory() as temporary:
                parquet_path = Path(temporary) / "smoke.parquet"
                frame.to_parquet(parquet_path)
                if len(pd.read_parquet(parquet_path)) != len(frame):
                    raise RuntimeError("The packaged Parquet reader returned wrong data.")
            log_event(
                "application",
                "smoke_fit",
                "Smoke test trained a miniature model and read Parquet: "
                f"accuracy={result['metrics'].get('accuracy')}",
            )
            # The bundled Jupyter server must start, launch a kernel from its own
            # kernelspec and execute a cell that imports the course stack.
            jupyter = context.jupyter()
            jupyter.start()
            info = jupyter.wait_ready(timeout=240)
            output = jupyter.execute(
                info,
                "import numpy, pandas, sklearn, matplotlib.pyplot as plt\nprint(6 * 7)",
                timeout=240,
            )
            if "42" not in output:
                raise RuntimeError(f"The local Jupyter kernel returned {output!r} instead of 42.")
            log_event(
                "application",
                "smoke_jupyter",
                f"Smoke test ran a cell in the local Jupyter server on port {info.port}.",
            )
            jupyter.stop()
            if os.environ.get("FURINA_SMOKE_WEBVIEW") == "1":
                _smoke_notebook_view(window)
            for page in (
                "projects",
                "datasets",
                "models",
                "training",
                "experiments",
                "evaluation",
                "inference",
                "artifacts",
                "monitoring",
                "academy",
                "diagnostics",
                "settings",
                "dashboard",
            ):
                window.navigate(page)
            QTimer.singleShot(400, window.close)

        QTimer.singleShot(400, smoke)

    exit_code = app.exec()
    try:
        context.shutdown()
    except Exception:  # noqa: BLE001 - shutdown must not mask the exit code
        logger.exception("Shutdown failed")
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
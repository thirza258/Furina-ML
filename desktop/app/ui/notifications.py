"""Desktop notifications through the system tray, with an in-app fallback."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from app.ui.icons import app_icon


class Notifier(QObject):
    def __init__(self, window: Any) -> None:
        super().__init__(window)
        self.window = window
        self.context = window.context
        self.tray: QSystemTrayIcon | None = None
        self._create_tray()

    def _create_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(app_icon(), self)
        self.tray.setToolTip("Furina-ML Desktop")
        menu = QMenu()
        show_action = menu.addAction("Show Furina-ML")
        show_action.triggered.connect(self._show_window)
        quit_action = menu.addAction("Quit")
        quit_action.triggered.connect(self.window.close)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._activated)
        self.tray.show()

    def _activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            self._show_window()

    def _show_window(self) -> None:
        self.window.showNormal()
        self.window.raise_()
        self.window.activateWindow()

    def _enabled(self, kind: str) -> bool:
        config = self.context.config
        return bool(
            {
                "started": config.notify_training_started,
                "completed": config.notify_training_finished,
                "failed": config.notify_training_failed,
                "cancelled": config.notify_training_finished,
                "download": config.notify_downloads,
                "disk": config.notify_low_disk,
            }.get(kind, True)
        )

    def notify(self, kind: str, title: str, message: str) -> None:
        if not self._enabled(kind):
            return
        self.window.statusBar().showMessage(f"{title} — {message}", 8000)
        if self.tray is not None and self.tray.isVisible():
            try:
                self.tray.showMessage(title, message, app_icon(), 6000)
            except Exception:  # noqa: BLE001 - some desktops reject tray messages
                pass

    def dispose(self) -> None:
        if self.tray is not None:
            self.tray.hide()
            self.tray.deleteLater()
            self.tray = None
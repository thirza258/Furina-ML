"""F22 — Settings: general, storage, servers, training, updates."""

from __future__ import annotations

import json
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.api.client import ApiClient, ApiError
from app.context import AppContext
from app.core.config import ServerConfig
from app.core.logging import log_dir
from app.core.paths import app_data_dir
from app.services.projects import ProjectError
from app.ui.dialogs.first_run import FirstRunWizard
from app.ui.dialogs.server_dialog import ServerDialog
from app.ui.pages.base import BasePage, content_layout
from app.ui.theme import apply_theme
from app.version import APP_VERSION, is_newer
from app.ui.widgets.common import (
    InfoBanner,
    PageHeader,
    make_table,
    selected_row_data,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


def _browse_dir(line: QLineEdit, parent: QWidget) -> QWidget:
    widget = QWidget()
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    line.setMinimumWidth(280)
    row.addWidget(line, 1)
    button = QPushButton("Browse…")

    def browse() -> None:
        path = QFileDialog.getExistingDirectory(parent, "Choose a folder", line.text())
        if path:
            line.setText(path)

    button.clicked.connect(browse)
    row.addWidget(button)
    return widget


class SettingsPage(BasePage):
    theme_changed = pyqtSignal(str)
    onboarding_requested = pyqtSignal()

    def _build(self) -> None:
        self._servers: list[ServerConfig] = []
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Settings", "Preferences are stored per user; credentials go to the OS keychain."
        )
        header_layout.addWidget(self.page_header, 1)
        self.save_button = QPushButton("Save settings")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self._save)
        header_layout.addWidget(self.save_button)
        layout.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._general_tab(), "General")
        self.tabs.addTab(self._storage_tab(), "Storage and runtime")
        self.tabs.addTab(self._servers_tab(), "Servers")
        self.tabs.addTab(self._training_tab(), "Training")
        self.tabs.addTab(self._updates_tab(), "Updates")
        layout.addWidget(self.tabs, 1)

    # -- tabs ----------------------------------------------------------------
    def _general_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        form = QFormLayout()
        form.setSpacing(10)
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("System", "system")
        self.theme_combo.addItem("Dark", "dark")
        self.theme_combo.addItem("Light", "light")
        form.addRow("Theme", self.theme_combo)
        self.language_combo = QComboBox()
        self.language_combo.addItem("English", "en")
        self.language_combo.setEnabled(False)
        self.language_combo.setToolTip("More languages are planned; the interface is English for now.")
        form.addRow("Language", self.language_combo)
        self.platform_combo = QComboBox()
        self.platform_combo.addItem("This computer only", "local")
        self.platform_combo.addItem("This computer + remote servers", "hybrid")
        self.platform_combo.setToolTip(
            "Training and notebooks always run on this computer by default. With remote "
            "servers enabled, a configured server is an extra choice in Training → Run on."
        )
        form.addRow("Platform mode", self.platform_combo)
        self.restore_check = QCheckBox("Reopen the last project on startup")
        form.addRow("", self.restore_check)
        self.start_minimized = QCheckBox("Start minimized (tray)")
        form.addRow("", self.start_minimized)
        layout.addLayout(form)

        notifications = QLabel("Notifications")
        notifications.setObjectName("sectionTitle")
        layout.addWidget(notifications)
        self.notify_started = QCheckBox("Training started")
        self.notify_finished = QCheckBox("Training completed")
        self.notify_failed = QCheckBox("Training failed")
        self.notify_downloads = QCheckBox("Download completed")
        self.notify_disk = QCheckBox("Low disk space")
        for box in (
            self.notify_started,
            self.notify_finished,
            self.notify_failed,
            self.notify_downloads,
            self.notify_disk,
        ):
            layout.addWidget(box)

        layout.addWidget(QLabel("Logging"))
        form = QFormLayout()
        self.log_level = QComboBox()
        for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
            self.log_level.addItem(level, level)
        form.addRow("Log level", self.log_level)
        logs_button = QPushButton("Open log folder")
        logs_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir())))
        )
        form.addRow("", logs_button)
        layout.addLayout(form)
        self.credential_note = QLabel("")
        self.credential_note.setObjectName("muted")
        self.credential_note.setWordWrap(True)
        layout.addWidget(self.credential_note)
        onboarding = QPushButton("Run first-run setup again")
        onboarding.clicked.connect(self._rerun_onboarding)
        layout.addWidget(onboarding, 0)
        layout.addStretch(1)
        return page

    def _storage_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        note = InfoBanner(
            "Storage changes need a restart",
            "The workspace and cache directories are opened when the application starts. "
            "Save, then restart Furina-ML to use new locations. Existing projects are not "
            "moved automatically.",
            severity="info",
        )
        layout.addWidget(note)
        form = QFormLayout()
        form.setSpacing(10)
        self.workspace = QLineEdit()
        form.addRow("Workspace", _browse_dir(self.workspace, self))
        self.model_cache = QLineEdit()
        form.addRow("Model cache", _browse_dir(self.model_cache, self))
        self.dataset_root = QLineEdit()
        form.addRow("Default dataset folder", _browse_dir(self.dataset_root, self))
        self.artifact_root = QLineEdit()
        form.addRow("Artifact folder", _browse_dir(self.artifact_root, self))
        layout.addLayout(form)
        self.runtime_note = QLabel("")
        self.runtime_note.setObjectName("muted")
        self.runtime_note.setWordWrap(True)
        layout.addWidget(self.runtime_note)
        environment = QLabel(
            "The desktop never modifies the system Python environment. Use a virtual "
            "environment or the packaged build; install extra packages inside that "
            "environment only after reviewing them."
        )
        environment.setObjectName("faint")
        environment.setWordWrap(True)
        layout.addWidget(environment)
        layout.addStretch(1)
        return page

    def _servers_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(9)
        note = InfoBanner(
            "Remote Furina-ML servers",
            "The desktop talks to the same /api/ endpoints the web workbench uses. "
            "TLS verification stays on unless you explicitly disable it for a server "
            "you control.",
            severity="info",
        )
        layout.addWidget(note)
        self.server_table = make_table(
            ["Name", "URL", "Authentication", "Last connected"], sortable=False
        )
        self.server_table.setMinimumHeight(150)
        layout.addWidget(self.server_table)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add server")
        add_button.setObjectName("primary")
        add_button.clicked.connect(self._add_server)
        buttons.addWidget(add_button)
        edit_button = QPushButton("Edit")
        edit_button.clicked.connect(self._edit_server)
        buttons.addWidget(edit_button)
        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(self._remove_server)
        buttons.addWidget(remove_button)
        test_button = QPushButton("Test connection")
        test_button.clicked.connect(self._test_server)
        buttons.addWidget(test_button)
        active_button = QPushButton("Set active")
        active_button.clicked.connect(self._set_active_server)
        buttons.addWidget(active_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.server_status = QLabel("")
        self.server_status.setObjectName("muted")
        self.server_status.setWordWrap(True)
        layout.addWidget(self.server_status)
        layout.addStretch(1)
        return page

    def _training_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        form = QFormLayout()
        form.setSpacing(10)
        self.default_test_size = QDoubleSpinBox()
        self.default_test_size.setRange(0.05, 0.95)
        self.default_test_size.setSingleStep(0.05)
        self.default_test_size.setDecimals(2)
        form.addRow("Default test size", self.default_test_size)
        self.default_cv = QSpinBox()
        self.default_cv.setRange(0, 10)
        self.default_cv.setSpecialValueText("CV off")
        form.addRow("Default CV folds", self.default_cv)
        self.default_seed = QSpinBox()
        self.default_seed.setRange(0, 2_147_483_647)
        form.addRow("Default random seed", self.default_seed)
        self.default_scale = QCheckBox("Scale numeric features by default")
        form.addRow("", self.default_scale)
        self.default_task = QComboBox()
        self.default_task.addItem("Auto-detect", "auto")
        self.default_task.addItem("Classification", "classification")
        self.default_task.addItem("Regression", "regression")
        form.addRow("Default task", self.default_task)
        layout.addLayout(form)
        note = QLabel(
            "The built-in engine is scikit-learn for tabular data. Deep-learning "
            "configurations (epochs, batch size, precision) are not exposed because this "
            "runtime does not implement that backend; use the notebook workbench or a "
            "remote deployment for those workflows."
        )
        note.setObjectName("faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _updates_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        self.check_updates = QCheckBox("Check for updates when the application starts")
        layout.addWidget(self.check_updates)
        form = QFormLayout()
        self.update_feed = QLineEdit()
        self.update_feed.setPlaceholderText("https://example.com/furina-latest.json")
        form.addRow("Update feed URL", self.update_feed)
        layout.addLayout(form)
        check_button = QPushButton("Check now")
        check_button.clicked.connect(self._check_updates)
        layout.addWidget(check_button, 0)
        self.update_status = QLabel(f"Current version: {APP_VERSION}")
        self.update_status.setWordWrap(True)
        self.update_status.setObjectName("muted")
        layout.addWidget(self.update_status)
        note = QLabel(
            "Update checks are a plain GET to the URL you configure. Furina-ML sends no "
            "project data, identifiers or configuration. Updates never remove projects, "
            "datasets or artifacts."
        )
        note.setObjectName("faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    # -- loading -------------------------------------------------------------
    def refresh(self) -> None:
        config = self.context.config
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(config.theme)))
        self.platform_combo.setCurrentIndex(
            max(0, self.platform_combo.findData(config.platform()))
        )
        self.language_combo.setCurrentIndex(max(0, self.language_combo.findData(config.language or "en")))
        self.restore_check.setChecked(config.restore_last_project)
        self.start_minimized.setChecked(config.start_minimized)
        self.notify_started.setChecked(config.notify_training_started)
        self.notify_finished.setChecked(config.notify_training_finished)
        self.notify_failed.setChecked(config.notify_training_failed)
        self.notify_downloads.setChecked(config.notify_downloads)
        self.notify_disk.setChecked(config.notify_low_disk)
        self.log_level.setCurrentIndex(max(0, self.log_level.findData(config.log_level)))
        self.credential_note.setText(
            "Credentials use the operating system keychain."
            if self.context.secrets.using_keychain
            else "No OS keychain is available; credentials use a 0600 file at "
            f"{self.context.secrets.fallback_path}."
        )
        self.workspace.setText(config.workspace)
        self.model_cache.setText(config.model_cache)
        self.dataset_root.setText(config.dataset_root)
        self.artifact_root.setText(config.artifact_root)
        from app.local.runtime import runtime_summary

        summary = runtime_summary()
        self.runtime_note.setText(
            f"Python {summary.get('python')} · scikit-learn {summary.get('sklearn') or 'missing'} · "
            f"pandas {summary.get('pandas') or 'missing'} · "
            f"{'isolated environment' if summary.get('venv') else 'system environment'}"
        )
        self.default_test_size.setValue(config.training.test_size)
        self.default_cv.setValue(config.training.cv_folds)
        self.default_seed.setValue(config.training.random_state)
        self.default_scale.setChecked(config.training.scale_features)
        self.default_task.setCurrentIndex(
            max(0, self.default_task.findData(config.training.task_type))
        )
        self.check_updates.setChecked(config.check_updates)
        self.update_feed.setText(config.update_feed_url)
        self._servers = list(config.servers)
        self._refresh_server_table()

    def _refresh_server_table(self) -> None:
        rows = [
            (
                server.name + (" · active" if server.id == self.context.config.active_server_id else ""),
                server.base_url,
                server.auth_mode,
                server.last_connected_at[:19].replace("T", " ") or "—",
            )
            for server in self._servers
        ]
        set_table_rows(self.server_table, rows, data=[server.id for server in self._servers])

    def _selected_server(self) -> ServerConfig | None:
        server_id = selected_row_data(self.server_table)
        return next(
            (server for server in self._servers if server.id == server_id), None
        )

    # -- servers -------------------------------------------------------------
    def _add_server(self) -> None:
        dialog = ServerDialog(secrets=self.context.secrets, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        server = ServerConfig(
            id=f"srv-{uuid.uuid4().hex[:8]}",
            name=str(values["name"]),
            base_url=str(values["base_url"]),
            auth_mode=str(values["auth_mode"]),
            username=str(values["username"]),
            verify_tls=bool(values["verify_tls"]),
            allow_insecure_http=bool(values["allow_insecure_http"]),
            saved_secret=bool(values["secret"]),
        )
        if values["secret"]:
            key = server.token_key() if server.auth_mode == "token" else server.password_key()
            self.context.secrets.set(key, str(values["secret"]))
        self._servers.append(server)
        if not self.context.config.active_server_id:
            self.context.config.active_server_id = server.id
        self._apply_servers()
        self._refresh_server_table()

    def _edit_server(self) -> None:
        server = self._selected_server()
        if server is None:
            return
        dialog = ServerDialog(server, secrets=self.context.secrets, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        server.name = str(values["name"])
        server.base_url = str(values["base_url"])
        server.auth_mode = str(values["auth_mode"])
        server.username = str(values["username"])
        server.verify_tls = bool(values["verify_tls"])
        server.allow_insecure_http = bool(values["allow_insecure_http"])
        if values["secret"]:
            key = server.token_key() if server.auth_mode == "token" else server.password_key()
            self.context.secrets.set(key, str(values["secret"]))
            server.saved_secret = True
        self._apply_servers()
        self._refresh_server_table()

    def _remove_server(self) -> None:
        server = self._selected_server()
        if server is None:
            return
        answer = QMessageBox.question(
            self,
            "Remove server?",
            f"Remove '{server.name}' and its saved credential?",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._servers = [item for item in self._servers if item.id != server.id]
        self.context.secrets.delete(server.token_key())
        self.context.secrets.delete(server.password_key())
        if self.context.config.active_server_id == server.id:
            self.context.config.active_server_id = self._servers[0].id if self._servers else ""
        self._apply_servers()
        self._refresh_server_table()

    def _set_active_server(self) -> None:
        server = self._selected_server()
        if server is None:
            return
        self.context.config.active_server_id = server.id
        self.context.save_config()
        self._refresh_server_table()
        self.status(f"{server.name} is now the active server")

    def _apply_servers(self) -> None:
        self.context.config.servers = list(self._servers)
        self.context.reload_servers()
        self.context.save_config()

    def _test_server(self) -> None:
        server = self._selected_server()
        if server is None:
            return
        token = password = ""
        if server.auth_mode == "token":
            token = self.context.secrets.get(server.token_key()) or ""
        elif server.auth_mode == "password":
            password = self.context.secrets.get(server.password_key()) or ""
        self.server_status.setText(f"Testing {server.name}…")

        def test() -> dict[str, Any]:
            client = ApiClient(
                server.base_url,
                token=token,
                username=server.username,
                password=password,
                verify_tls=server.verify_tls,
                allow_insecure_http=server.allow_insecure_http,
            )
            return client.test_connection()

        worker = FunctionWorker(test)
        worker.succeeded.connect(self._test_ok)
        worker.failed.connect(self._test_failed)
        start_worker(self, worker)

    def _test_ok(self, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        server = self._selected_server()
        if server is not None:
            from app.core.jsonutil import utc_now

            server.last_connected_at = utc_now()
            self.context.save_config()
            self._refresh_server_table()
        self.server_status.setText(
            "Connected. Version: "
            + str(data.get("version") or data.get("app_version") or "unknown")
        )

    def _test_failed(self, message: str, _details: str) -> None:
        self.server_status.setText(message)

    # -- save ----------------------------------------------------------------
    def _save(self) -> None:
        config = self.context.config
        previous_workspace = config.workspace
        previous_platform = config.platform()
        config.theme = str(self.theme_combo.currentData())
        config.platform_mode = str(self.platform_combo.currentData())
        config.restore_last_project = self.restore_check.isChecked()
        config.start_minimized = self.start_minimized.isChecked()
        config.notify_training_started = self.notify_started.isChecked()
        config.notify_training_finished = self.notify_finished.isChecked()
        config.notify_training_failed = self.notify_failed.isChecked()
        config.notify_downloads = self.notify_downloads.isChecked()
        config.notify_low_disk = self.notify_disk.isChecked()
        config.log_level = str(self.log_level.currentData())
        config.workspace = self.workspace.text().strip() or config.workspace
        config.model_cache = self.model_cache.text().strip()
        config.dataset_root = self.dataset_root.text().strip()
        config.artifact_root = self.artifact_root.text().strip()
        config.training.test_size = self.default_test_size.value()
        config.training.cv_folds = self.default_cv.value()
        config.training.random_state = self.default_seed.value()
        config.training.scale_features = self.default_scale.isChecked()
        config.training.task_type = str(self.default_task.currentData())
        config.check_updates = self.check_updates.isChecked()
        config.update_feed_url = self.update_feed.text().strip()
        config.servers = list(self._servers)
        try:
            config.ensure_directories()
            config.save(self.context.config_path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save settings", str(exc))
            return
        self.theme_changed.emit(config.theme)
        self.context.events.publish("config.changed", config.to_dict())
        self.context.reload_servers()
        self.status("Settings saved")
        restart = (
            config.workspace != previous_workspace
            or config.platform() != previous_platform
        )
        if restart:
            QMessageBox.information(
                self,
                "Restart required",
                "The workspace or platform mode changed. Restart Furina-ML Desktop to "
                "apply it. Your existing projects were not moved.",
            )

    def _rerun_onboarding(self) -> None:
        wizard = FirstRunWizard(self.context.config, self)
        if wizard.exec() != QDialog.DialogCode.Accepted:
            return
        config, token = wizard.apply_to(self.context.config)
        if token:
            server = config.active_server()
            if server is not None:
                self.context.secrets.set(server.token_key(), token)
        try:
            config.save(self.context.config_path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save setup", str(exc))
            return
        QMessageBox.information(
            self,
            "Setup saved",
            "Restart Furina-ML Desktop to apply the new workspace and platform choice.",
        )

    # -- updates -------------------------------------------------------------
    def _check_updates(self) -> None:
        url = self.update_feed.text().strip()
        if not url.lower().startswith(("https://", "http://")):
            self.update_status.setText("Enter an http(s) update feed URL first.")
            return
        if url.lower().startswith("http://"):
            self.update_status.setText("Use an https:// update feed.")
            return
        self.update_status.setText("Checking…")

        def fetch() -> dict[str, Any]:
            request = urllib.request.Request(
                url, headers={"User-Agent": f"Furina-ML-Desktop/{APP_VERSION}"}
            )
            with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
                payload = json.loads(response.read(4096).decode("utf-8"))
            return payload if isinstance(payload, dict) else {}

        worker = FunctionWorker(fetch)
        worker.succeeded.connect(self._update_ok)
        worker.failed.connect(self._update_failed)
        start_worker(self, worker)

    def _update_failed(self, message: str, _details: str) -> None:
        self.update_status.setText(f"Update check failed: {message}")

    def _update_ok(self, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        version = str(data.get("version") or "")
        if version and is_newer(version):
            url = str(data.get("url") or "")
            self.update_status.setText(
                f"Update available: {version} (current {APP_VERSION}). "
                + (f"Download: {url}" if url else "No download URL was provided.")
            )
        else:
            self.update_status.setText(
                f"You are running the latest version ({APP_VERSION})."
            )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
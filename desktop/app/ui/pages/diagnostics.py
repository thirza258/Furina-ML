"""F27 — Diagnostics centre."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices, QGuiApplication
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.api.client import ApiClient, ApiError
from app.context import AppContext
from app.core.logging import log_dir
from app.local.runtime import RuntimeCheck, cuda_diagnostics, run_checks
from app.ui.pages.base import BasePage, content_layout
from app.ui.theme import active_theme
from app.ui.widgets.common import InfoBanner, PageHeader, make_table, set_table_rows
from app.workers.base import FunctionWorker, start_worker


class DiagnosticsPage(BasePage):
    def _build(self) -> None:
        self._checks: list[RuntimeCheck] = []
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Diagnostics",
            "Runtime, packages, GPU, storage and remote connectivity — with fixes.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.run_button = QPushButton("Run checks")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._run)
        header_layout.addWidget(self.run_button)
        self.copy_button = QPushButton("Copy report")
        self.copy_button.clicked.connect(self._copy)
        header_layout.addWidget(self.copy_button)
        layout.addWidget(header)

        self.banner = InfoBanner(
            "Environment policy",
            "Furina-ML never installs packages or modifies GPU drivers automatically. "
            "Repairs happen inside the isolated runtime environment chosen for this install.",
            severity="info",
        )
        layout.addWidget(self.banner)
        options = QHBoxLayout()
        self.full_check = QCheckBox("Import PyTorch for a full CUDA check (slower)")
        options.addWidget(self.full_check)
        self.remote_check = QCheckBox("Check configured remote servers")
        self.remote_check.setChecked(True)
        options.addWidget(self.remote_check)
        options.addStretch(1)
        layout.addLayout(options)
        self.table = make_table(["Check", "Status", "Detail", "Suggested fix"], sortable=False)
        self.table.setMinimumHeight(380)
        layout.addWidget(self.table, 1)
        actions = QHBoxLayout()
        gpu_button = QPushButton("GPU diagnostics")
        gpu_button.clicked.connect(self._gpu_report)
        actions.addWidget(gpu_button)
        logs_button = QPushButton("Open logs")
        logs_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir())))
        )
        actions.addWidget(logs_button)
        actions.addStretch(1)
        layout.addLayout(actions)

    def refresh(self) -> None:
        if not self._checks:
            self._run()

    def _extra_checks(self) -> list[RuntimeCheck]:
        checks: list[RuntimeCheck] = []
        for server in self.context.config.servers:
            token = password = ""
            if server.auth_mode == "token":
                token = self.context.secrets.get(server.token_key()) or ""
            elif server.auth_mode == "password":
                password = self.context.secrets.get(server.password_key()) or ""
            try:
                client = ApiClient(
                    server.base_url,
                    token=token,
                    username=server.username,
                    password=password,
                    verify_tls=server.verify_tls,
                    allow_insecure_http=server.allow_insecure_http,
                )
                health = client.health()
                checks.append(
                    RuntimeCheck(
                        f"server:{server.id}",
                        f"Server · {server.name}",
                        "ok",
                        f"{server.base_url} · version {health.get('version') or 'unknown'}",
                    )
                )
            except (ApiError, ValueError) as exc:
                message = getattr(exc, "message", str(exc))
                suggestion = getattr(exc, "suggestion", "")
                checks.append(
                    RuntimeCheck(
                        f"server:{server.id}",
                        f"Server · {server.name}",
                        "warn",
                        message,
                        suggestion or "Check the URL and server health.",
                    )
                )
        return checks

    def _run(self) -> None:
        self.run_button.setEnabled(False)
        self.run_button.setText("Checking…")
        full = self.full_check.isChecked()
        check_remote = self.remote_check.isChecked()
        extra = self._extra_checks if check_remote else None
        workspace = Path(self.context.config.workspace_path)
        worker = FunctionWorker(
            lambda: run_checks(workspace, full=full, extra=extra)
        )
        worker.succeeded.connect(self._done)
        worker.failed.connect(self._failed)
        start_worker(self, worker)

    def _done(self, checks: object) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run checks")
        self._checks = list(checks or []) if isinstance(checks, list) else []
        theme = active_theme()
        rows = []
        colors = []
        for check in self._checks:
            rows.append(
                (
                    check.label,
                    check.status.upper(),
                    check.detail,
                    check.fix or "—",
                )
            )
            colors.append(
                theme.success
                if check.status == "ok"
                else theme.danger
                if check.status == "error"
                else theme.warning
            )
        set_table_rows(self.table, rows, colors=colors)
        errors = [check for check in self._checks if check.status == "error"]
        warnings = [check for check in self._checks if check.status == "warn"]
        if errors:
            self.banner.setStyleSheet(
                f"QFrame#subtle {{ border-left: 3px solid {theme.danger}; border-radius: 8px; }}"
            )
            self.banner.message.setText(
                f"{len(errors)} blocking issue(s). "
                + " ".join(check.fix or check.label for check in errors)
            )
        elif warnings:
            self.banner.setStyleSheet(
                f"QFrame#subtle {{ border-left: 3px solid {theme.warning}; border-radius: 8px; }}"
            )
            self.banner.message.setText(
                f"{len(warnings)} warning(s). Optional components may be unavailable."
            )
        else:
            self.banner.setStyleSheet(
                f"QFrame#subtle {{ border-left: 3px solid {theme.success}; border-radius: 8px; }}"
            )
            self.banner.message.setText("All checks passed.")

    def _failed(self, message: str, _details: str) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run checks")
        self.banner.message.setText(f"Diagnostics failed: {message}")

    def _copy(self) -> None:
        lines = [
            "Furina-ML Desktop diagnostics",
            f"Workspace: {self.context.config.workspace}",
            "",
        ]
        for check in self._checks:
            lines.append(f"[{check.status.upper()}] {check.label}: {check.detail}")
            if check.fix:
                lines.append(f"    fix: {check.fix}")
        lines.extend(["", cuda_diagnostics()])
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.status("Diagnostics report copied to the clipboard")

    def _gpu_report(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("GPU diagnostics")
        dialog.resize(700, 480)
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(cuda_diagnostics())
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._checks:
            self._run()
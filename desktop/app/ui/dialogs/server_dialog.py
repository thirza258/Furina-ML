"""Add/edit a remote Furina-ML server and test the connection."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.api.client import ApiClient, ApiError, normalize_base_url
from app.core.config import ServerConfig
from app.ui.widgets.common import InfoBanner
from app.workers.base import FunctionWorker, start_worker


class ServerDialog(QDialog):
    def __init__(
        self,
        server: ServerConfig | None = None,
        *,
        secrets=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit server" if server else "Add Furina-ML server")
        self.setMinimumWidth(540)
        self._server = server
        self._secrets = secrets
        self._worker: FunctionWorker | None = None
        self._workers: list[FunctionWorker] = []
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        note = QLabel(
            "The desktop connects to a running Furina-ML deployment. HTTPS is required "
            "for remote hosts; plain HTTP is only accepted for localhost."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        form.setSpacing(8)
        self.name = QLineEdit(server.name if server else "")
        self.name.setPlaceholderText("GPU server")
        form.addRow("Display name", self.name)
        self.url = QLineEdit(server.base_url if server else "https://")
        self.url.setPlaceholderText("https://furina.example.com")
        form.addRow("Server URL", self.url)
        self.auth = QComboBox()
        self.auth.addItem("No authentication", "none")
        self.auth.addItem("API token (Bearer)", "token")
        self.auth.addItem("Username and password", "password")
        if server:
            index = self.auth.findData(server.auth_mode)
            if index >= 0:
                self.auth.setCurrentIndex(index)
        self.auth.currentIndexChanged.connect(self._sync_auth_fields)
        form.addRow("Authentication", self.auth)
        self.username = QLineEdit(server.username if server else "")
        form.addRow("Username", self.username)
        self.secret = QLineEdit()
        self.secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.secret.setPlaceholderText(
            "Leave blank to keep the saved credential" if server else "Token or password"
        )
        form.addRow("Credential", self.secret)
        self.verify_tls = QCheckBox("Verify TLS certificate")
        self.verify_tls.setChecked(server.verify_tls if server else True)
        form.addRow("", self.verify_tls)
        self.insecure = QCheckBox("Allow plain HTTP for a non-local host (not recommended)")
        self.insecure.setChecked(server.allow_insecure_http if server else False)
        form.addRow("", self.insecure)
        layout.addLayout(form)
        test_row = QVBoxLayout()
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self._test)
        test_row.addWidget(self.test_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.test_result = InfoBanner(
            "Not tested",
            "Testing checks /api/health/ and the authentication flow.",
            severity="info",
        )
        test_row.addWidget(self.test_result)
        layout.addLayout(test_row)
        self.error = QLabel()
        self.error.setStyleSheet("color: #ff6b81;")
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("primary")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync_auth_fields()
        if self._secrets is not None:
            self.test_result.setVisible(False)

    def _sync_auth_fields(self) -> None:
        mode = str(self.auth.currentData())
        self.username.setEnabled(mode == "password")
        self.secret.setEnabled(mode != "none")
        self.secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.secret.setToolTip(
            "Credentials are stored in the operating system keychain when available."
        )

    def _existing_secret(self) -> str:
        if self._server is None or self._secrets is None:
            return ""
        key = (
            self._server.token_key()
            if self._server.auth_mode == "token"
            else self._server.password_key()
        )
        return self._secrets.get(key) or ""

    def _build_client(self) -> ApiClient:
        mode = str(self.auth.currentData())
        secret = self.secret.text() or self._existing_secret()
        return ApiClient(
            self.url.text().strip(),
            token=secret if mode == "token" else "",
            username=self.username.text().strip() if mode == "password" else "",
            password=secret if mode == "password" else "",
            verify_tls=self.verify_tls.isChecked(),
            allow_insecure_http=self.insecure.isChecked(),
        )

    def _test(self) -> None:
        self.error.setVisible(False)
        try:
            self._build_client()
        except (ValueError, ApiError) as exc:
            self._show_error(str(exc))
            return
        self.test_button.setEnabled(False)
        self.test_result.message.setText("Contacting the server…")
        self._worker = FunctionWorker(self._build_client().test_connection)
        self._worker.succeeded.connect(self._test_ok)
        self._worker.failed.connect(self._test_failed)
        start_worker(self, self._worker)

    def _test_ok(self, payload: object) -> None:
        self.test_button.setEnabled(True)
        data = payload if isinstance(payload, dict) else {}
        self.test_result.setVisible(True)
        self.test_result.message.setText(
            "Connected. Server version: "
            + str(data.get("version") or data.get("app_version") or "unknown")
            + (
                ""
                if data.get("authenticated") is not False
                else f" · Authentication failed: {data.get('authentication_error', '')}"
            )
        )

    def _test_failed(self, message: str, details: str) -> None:
        del details
        self.test_button.setEnabled(True)
        self.test_result.setVisible(True)
        self.test_result.message.setText(message)

    def _show_error(self, message: str) -> None:
        self.error.setText(message)
        self.error.setVisible(True)

    def _accept(self) -> None:
        try:
            url = normalize_base_url(
                self.url.text().strip(),
                allow_insecure_http=self.insecure.isChecked(),
            )
        except ValueError as exc:
            self._show_error(str(exc))
            return
        mode = str(self.auth.currentData())
        if mode == "password" and not self.username.text().strip():
            self._show_error("Enter the username for password authentication.")
            return
        if mode != "none" and not (self.secret.text() or self._existing_secret()):
            self._show_error("Enter the token or password for this server.")
            return
        self.accept()

    def values(self) -> dict[str, object]:
        mode = str(self.auth.currentData())
        return {
            "name": self.name.text().strip() or self.url.text().strip(),
            "base_url": normalize_base_url(
                self.url.text().strip(),
                allow_insecure_http=self.insecure.isChecked(),
            ),
            "auth_mode": mode,
            "username": self.username.text().strip() if mode == "password" else "",
            "secret": self.secret.text() if mode != "none" else "",
            "verify_tls": self.verify_tls.isChecked(),
            "allow_insecure_http": self.insecure.isChecked(),
        }
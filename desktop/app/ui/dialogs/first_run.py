"""First-run wizard: platform, workspace, hardware, runtime and server."""

from __future__ import annotations

import uuid
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWizard,
    QWizardPage,
    QWidget,
)

from app.core.config import AppConfig, ServerConfig
from app.core.paths import human_size
from app.local.gpu import snapshot
from app.local.runtime import run_checks
from app.ui.widgets.common import InfoBanner, make_table, set_table_rows
from app.version import APP_VERSION


def _browse_row(line: QLineEdit, directory: bool = True) -> QWidget:
    widget = QWidget()
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(line, 1)
    button = QPushButton("Browse…")
    row.addWidget(button)

    def browse() -> None:
        path = QFileDialog.getExistingDirectory(widget, "Choose a folder", line.text()) if directory else ""
        if path:
            line.setText(path)

    button.clicked.connect(browse)
    return widget


class PlatformPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("How would you like to use Furina-ML?")
        self.setSubTitle("You can change this later in Settings.")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QRadioButton] = {}
        options = (
            (
                "local",
                "This computer (recommended)",
                "Training and Jupyter notebooks run on this computer. No server or internet required.",
            ),
            (
                "hybrid",
                "This computer + remote servers",
                "Everything still runs locally by default; a Furina-ML server is an extra "
                "choice when you start a training run.",
            ),
        )
        for value, title, description in options:
            radio = QRadioButton(f"{title}\n{description}")
            radio.setObjectName("platformCard")
            radio.setProperty("mode", value)
            radio.setMinimumHeight(72)
            layout.addWidget(radio)
            self.group.addButton(radio)
            self.buttons[value] = radio
        self.buttons["local"].setChecked(True)
        layout.addStretch(1)

    def mode(self) -> str:
        for value, button in self.buttons.items():
            if button.isChecked():
                return value
        return "local"


class WorkspacePage(QWizardPage):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.setTitle("Choose your workspace")
        self.setSubTitle("Projects, models and artifacts live here. Existing files are never overwritten.")
        layout = QFormLayout(self)
        layout.setSpacing(10)
        self.workspace = QLineEdit(config.workspace)
        layout.addRow("Workspace", _browse_row(self.workspace))
        self.model_cache = QLineEdit(config.model_cache or str(Path(config.workspace) / "models"))
        layout.addRow("Model cache", _browse_row(self.model_cache))
        layout.addRow(QLabel("Datasets and artifacts are kept inside each project."))

    def values(self) -> dict[str, str]:
        return {
            "workspace": self.workspace.text().strip() or str(Path.home() / "Furina-ML"),
            "model_cache": self.model_cache.text().strip(),
        }


class HardwarePage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Detect hardware")
        self.setSubTitle("Detection is local and read-only.")
        layout = QVBoxLayout(self)
        self.details = QLabel("Detecting…")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)
        refresh = QPushButton("Detect again")
        refresh.clicked.connect(self.detect)
        layout.addWidget(refresh, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)

    def initializePage(self) -> None:  # noqa: N802
        self.detect()

    def detect(self) -> None:
        info = snapshot(Path.home())
        lines = [
            f"CPU: {info.cpu_name} · {info.cpu_cores} cores",
            f"Memory: {info.memory.total_mb / 1024:.1f} GB total · "
            f"{info.memory.available_mb / 1024:.1f} GB available",
            f"Storage: {human_size(info.disk_free)} free of {human_size(info.disk_total)}",
        ]
        if info.gpus:
            for gpu in info.gpus:
                lines.append(
                    f"GPU {gpu.index}: {gpu.name} · {gpu.memory_total_mb / 1024:.1f} GB VRAM"
                )
        else:
            lines.append(
                "GPU: no NVIDIA GPU detected. The built-in scikit-learn trainer runs on CPU."
            )
        self.details.setText("\n".join(lines))


class RuntimePage(QWizardPage):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self.setTitle("Check the local runtime")
        self.setSubTitle("Missing optional packages do not block local projects.")
        layout = QVBoxLayout(self)
        self.table = make_table(["Check", "Status", "Detail"], sortable=False)
        self.table.setMinimumHeight(240)
        layout.addWidget(self.table)
        self.banner = InfoBanner(
            "Runtime notes",
            "Required packages are bundled with the packaged desktop build.",
            severity="info",
        )
        layout.addWidget(self.banner)

    def initializePage(self) -> None:  # noqa: N802
        checks = run_checks(Path(self._config.workspace))
        rows = []
        for check in checks:
            rows.append((check.label, check.status.upper(), check.detail))
        set_table_rows(self.table, rows)
        errors = [check for check in checks if check.status == "error"]
        if errors:
            self.banner.message.setText(
                "Fix the errors below before training locally: "
                + "; ".join(check.fix or check.label for check in errors)
            )


class ServerPage(QWizardPage):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self.setTitle("Connect a Furina-ML server (optional)")
        self.setSubTitle("Skip this if you only want to work locally.")
        layout = QFormLayout(self)
        layout.setSpacing(10)
        self.enabled = QCheckBox("This workspace has a remote Furina-ML server")
        layout.addRow("", self.enabled)
        self.name = QLineEdit("Furina server")
        layout.addRow("Display name", self.name)
        self.url = QLineEdit("https://")
        layout.addRow("Server URL", self.url)
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("Optional API token; sign-in can be configured later")
        layout.addRow("API token", self.token)

    def validatePage(self) -> bool:  # noqa: N802
        if not self.enabled.isChecked():
            return True
        if not self.url.text().strip().lower().startswith(("https://", "http://localhost", "http://127.")):
            self.setSubTitle("Use an https:// URL for a remote server.")
            return False
        return True

    def server(self) -> ServerConfig | None:
        if not self.enabled.isChecked():
            return None
        return ServerConfig(
            id=f"srv-{uuid.uuid4().hex[:8]}",
            name=self.name.text().strip() or "Furina server",
            base_url=self.url.text().strip().rstrip("/"),
            auth_mode="token" if self.token.text() else "none",
            saved_secret=bool(self.token.text()),
        )

    def token_value(self) -> str:
        return self.token.text()


class FinishPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Ready to go")
        self.setSubTitle(f"Furina-ML Desktop {APP_VERSION}")
        layout = QVBoxLayout(self)
        label = QLabel(
            "The desktop is configured. Create a project, import a dataset and train "
            "your first model. You can revisit every choice in Settings."
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        layout.addStretch(1)


class FirstRunWizard(QWizard):
    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to Furina-ML")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setMinimumSize(720, 560)
        self._config = config
        self.platform_page = PlatformPage()
        self.workspace_page = WorkspacePage(config)
        self.hardware_page = HardwarePage()
        self.runtime_page = RuntimePage(config)
        self.server_page = ServerPage(config)
        self.finish_page = FinishPage()
        for page in (
            self.platform_page,
            self.workspace_page,
            self.hardware_page,
            self.runtime_page,
            self.server_page,
            self.finish_page,
        ):
            self.addPage(page)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Start using Furina-ML")
        self.setButtonText(QWizard.WizardButton.NextButton, "Continue")

    def apply_to(self, config: AppConfig) -> tuple[AppConfig, str]:
        """Write the wizard values into *config*; returns (config, server token)."""
        workspace = self.workspace_page.values()["workspace"]
        config.workspace = workspace
        config.model_cache = self.workspace_page.values()["model_cache"]
        config.platform_mode = self.platform_page.mode()
        server = self.server_page.server()
        if server is not None:
            config.servers = [server]
            config.active_server_id = server.id
            # A server added here is offered in Run on; training still defaults to local.
            config.platform_mode = "hybrid"
        config.onboarding_complete = True
        config.ensure_directories()
        return config, self.server_page.token_value()
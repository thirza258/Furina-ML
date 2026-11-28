"""F1 — Desktop dashboard: hardware, recent training and quick actions."""

from __future__ import annotations

from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.paths import human_size
from app.local.gpu import snapshot
from app.local.runtime import runtime_summary
from app.services.experiments import primary_metric
from app.ui.pages.base import BasePage, content_layout, scroll_page
from app.ui.theme import active_theme
from app.ui.widgets.common import (
    EmptyState,
    InfoBanner,
    PageHeader,
    StatCard,
    make_table,
    set_column_colors,
    set_table_rows,
)


class DashboardPage(BasePage):
    navigate = pyqtSignal(str)
    new_project_requested = pyqtSignal()
    import_dataset_requested = pyqtSignal()
    train_requested = pyqtSignal()
    connect_server_requested = pyqtSignal()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        layout = content_layout(content, spacing=16)

        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader("Dashboard", "Your local ML workstation at a glance.")
        header_layout.addWidget(self.page_header, 1)
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        for text, signal, primary in (
            ("New project", self.new_project_requested, False),
            ("Import dataset", self.import_dataset_requested, False),
            ("New training", self.train_requested, True),
        ):
            button = QPushButton(text)
            if primary:
                button.setObjectName("primary")
            button.clicked.connect(signal.emit)
            action_row.addWidget(button)
        header_layout.addLayout(action_row)
        layout.addWidget(header)

        self.banner_box = QVBoxLayout()
        self.banner_box.setSpacing(8)
        layout.addLayout(self.banner_box)

        hardware_title = QLabel("System resources")
        hardware_title.setObjectName("sectionTitle")
        layout.addWidget(hardware_title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        self.gpu_card = StatCard("GPU", "Detecting…", "", accent=active_theme().info)
        self.cpu_card = StatCard("CPU", "—", "", accent=active_theme().accent)
        self.ram_card = StatCard("Memory", "—", "", accent=active_theme().warning)
        self.storage_card = StatCard("Workspace storage", "—", "", accent=active_theme().chart_4)
        for index, card in enumerate(
            (self.gpu_card, self.cpu_card, self.ram_card, self.storage_card)
        ):
            grid.addWidget(card, 0, index)
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)

        lower = QHBoxLayout()
        lower.setSpacing(14)
        recent_card = QWidget()
        recent_layout = QVBoxLayout(recent_card)
        recent_layout.setContentsMargins(16, 14, 16, 16)
        recent_layout.setSpacing(8)
        recent_card.setObjectName("card")
        recent_header = QHBoxLayout()
        recent_label = QLabel("Recent training")
        recent_label.setObjectName("sectionTitle")
        recent_header.addWidget(recent_label, 1)
        view_all = QPushButton("View experiments")
        view_all.setObjectName("ghost")
        view_all.clicked.connect(lambda: self.navigate.emit("experiments"))
        recent_header.addWidget(view_all)
        recent_layout.addLayout(recent_header)
        self.recent_table = make_table(
            ["Experiment", "Model", "Dataset", "Status", "Metric", "Duration"]
        )
        self.recent_table.setMinimumHeight(210)
        self.recent_table.doubleClicked.connect(lambda _index: self.navigate.emit("experiments"))
        recent_layout.addWidget(self.recent_table)
        lower.addWidget(recent_card, 7)

        environment_card = QWidget()
        environment_card.setObjectName("card")
        environment_layout = QVBoxLayout(environment_card)
        environment_layout.setContentsMargins(16, 14, 16, 16)
        environment_layout.setSpacing(8)
        env_header = QHBoxLayout()
        env_label = QLabel("Environment")
        env_label.setObjectName("sectionTitle")
        env_header.addWidget(env_label, 1)
        diagnostics_button = QPushButton("Diagnostics")
        diagnostics_button.setObjectName("ghost")
        diagnostics_button.clicked.connect(lambda: self.navigate.emit("diagnostics"))
        env_header.addWidget(diagnostics_button)
        environment_layout.addLayout(env_header)
        self.env_lines = QVBoxLayout()
        self.env_lines.setSpacing(5)
        environment_layout.addLayout(self.env_lines)
        environment_layout.addStretch(1)
        connect_button = QPushButton("Connect server")
        connect_button.clicked.connect(self.connect_server_requested.emit)
        self.connect_button = connect_button
        environment_layout.addWidget(connect_button)
        lower.addWidget(environment_card, 3)
        layout.addLayout(lower)

        self.empty_card = EmptyState(
            "Create your first project",
            "A project groups datasets, experiments, models and artifacts. "
            "Start there, then import a dataset and train.",
            action="New project",
        )
        self.empty_card.button.clicked.connect(self.new_project_requested.emit)
        layout.addWidget(self.empty_card)
        layout.addStretch(1)

        outer.addWidget(scroll_page(content))
        self._timer = QTimer(self)
        self._timer.setInterval(2500)
        self._timer.timeout.connect(self._update_hardware)
        self._timer.start()

    # -- lifecycle -----------------------------------------------------------
    def refresh(self) -> None:
        project = self.context.active_project
        if project:
            self.page_header.set_subtitle(
                f"{project.name} · {project.type_label} · {project.root}"
            )
        else:
            self.page_header.set_subtitle(
                "No project is open. Create one to start a full lifecycle."
            )
        self.empty_card.setVisible(project is None)
        self._refresh_recent()
        self._refresh_environment()
        self._refresh_banners()
        self._update_hardware()

    def _refresh_recent(self) -> None:
        records = []
        if self.context.active_project is not None:
            records = self.context.experiment_store().list()[:8]
        theme = active_theme()
        rows = []
        colors = []
        for record in records:
            metric_name, metric_value = primary_metric(record)
            config = record.get("config") or {}
            metric = (
                f"{metric_name} {metric_value:.4f}"
                if metric_name and metric_value is not None
                else "—"
            )
            rows.append(
                (
                    str(record.get("name") or record.get("id")),
                    str(config.get("algorithm") or "—"),
                    str(record.get("dataset_name") or "—"),
                    str(record.get("state_label") or record.get("state")),
                    metric,
                    _duration(record.get("duration_seconds")),
                )
            )
            state = str(record.get("state"))
            colors.append(
                theme.success
                if state == "completed"
                else theme.danger
                if state == "failed"
                else theme.warning
                if state in ("queued", "preparing", "training", "evaluating", "saving", "downloading", "preprocessing")
                else theme.info
            )
        set_table_rows(self.recent_table, rows)
        set_column_colors(self.recent_table, 3, colors)
        self.connect_button.setVisible(self.context.config.platform() != "local")
        self.recent_table.setVisible(bool(rows))

    def _refresh_environment(self) -> None:
        while self.env_lines.count():
            item = self.env_lines.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        summary = runtime_summary()
        theme = active_theme()
        lines = [
            ("Python", summary.get("python") or "—"),
            ("scikit-learn", summary.get("sklearn") or "missing"),
            ("pandas", summary.get("pandas") or "missing"),
            ("PyTorch", summary.get("torch") or "optional, not installed"),
            ("CUDA driver", summary.get("cuda_driver") or "not detected"),
            ("Platform mode", self.context.config.platform()),
        ]
        for label, value in lines:
            widget = QWidget()
            row = QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            key = QLabel(label)
            key.setObjectName("muted")
            key.setMinimumWidth(100)
            value_label = QLabel(str(value))
            value_label.setWordWrap(True)
            if str(value) == "missing":
                value_label.setStyleSheet(f"color: {theme.danger};")
            row.addWidget(key)
            row.addWidget(value_label, 1)
            self.env_lines.addWidget(widget)

    def _refresh_banners(self) -> None:
        while self.banner_box.count():
            item = self.banner_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if self.context.recovery_notices:
            count = len(self.context.recovery_notices)
            banner = InfoBanner(
                f"{count} interrupted job{'s' if count != 1 else ''} recovered",
                "A previous session closed while training was active. Open Experiments "
                "to inspect the records; the tabular engine cannot resume mid-fit.",
                severity="warning",
                action="Review",
            )
            banner.action_clicked.connect(lambda: self.navigate.emit("experiments"))
            self.banner_box.addWidget(banner)
        summary = runtime_summary()
        missing = [
            label
            for label, value in (
                ("pandas", summary.get("pandas")),
                ("scikit-learn", summary.get("sklearn")),
            )
            if not value
        ]
        if missing:
            banner = InfoBanner(
                "The local ML engine is incomplete",
                f"Missing: {', '.join(missing)}. Local training is disabled until the "
                "desktop requirements are installed. Diagnostics shows the exact fix.",
                severity="danger",
                action="Diagnostics",
            )
            banner.action_clicked.connect(lambda: self.navigate.emit("diagnostics"))
            self.banner_box.addWidget(banner)
        if self.context.config.platform() in ("remote", "hybrid") and not self.context.config.servers:
            banner = InfoBanner(
                "No remote server configured",
                "Hybrid or remote mode is selected but no server is saved. Local work "
                "still runs in hybrid mode.",
                severity="info",
                action="Connect server",
            )
            banner.action_clicked.connect(self.connect_server_requested.emit)
            self.banner_box.addWidget(banner)

    def _update_hardware(self) -> None:
        if not self.isVisible():
            return
        try:
            info = snapshot(self.context.config.workspace_path)
        except Exception:  # noqa: BLE001 - detection is best-effort
            self.gpu_card.set_value("Unavailable", "Hardware detection failed")
            return
        theme = active_theme()
        if info.gpus:
            gpu = info.gpus[0]
            used = gpu.memory_used_mb / 1024
            total = gpu.memory_total_mb / 1024
            utilization = gpu.utilization_percent
            self.gpu_card.set_value(
                gpu.name,
                f"{used:.1f} / {total:.1f} GB VRAM"
                + (f" · {utilization}% utilization" if utilization is not None else ""),
                percent=utilization,
            )
        else:
            self.gpu_card.set_value(
                "No NVIDIA GPU",
                "The built-in scikit-learn engine runs on CPU. Remote servers can use GPUs.",
            )
        cpu_percent = info.cpu_percent or 0
        self.cpu_card.set_value(
            f"{info.cpu_cores} cores",
            f"{info.cpu_name[:52]} · {cpu_percent:.0f}% in use",
            percent=cpu_percent,
        )
        self.ram_card.set_value(
            f"{info.memory.used_mb / 1024:.1f} / {info.memory.total_mb / 1024:.1f} GB",
            f"{info.memory_percent:.0f}% in use",
            percent=info.memory_percent,
        )
        self.storage_card.set_value(
            f"{human_size(info.disk_free)} free",
            f"{human_size(info.disk_used)} of {human_size(info.disk_total)} used",
            percent=info.disk_percent,
        )
        if info.disk_total and info.disk_percent > 92:
            self.storage_card.value_label.setStyleSheet(f"color: {theme.danger};")
        else:
            self.storage_card.value_label.setStyleSheet("")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)


def _duration(seconds) -> str:
    try:
        total = int(float(seconds or 0))
    except (TypeError, ValueError):
        return "—"
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s" if total else "<1s"
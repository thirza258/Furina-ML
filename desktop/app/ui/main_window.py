"""Main application window and navigation shell."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from PyQt6.QtCore import QSettings, QTimer
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.paths import disk_usage
from app.local.gpu import snapshot
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectError
from app.ui.dialogs.project_dialogs import create_project
from app.ui.event_bridge import EventBridge
from app.ui.icons import app_icon
from app.ui.notifications import Notifier
from app.ui.pages.academy import AcademyPage
from app.ui.pages.artifacts import ArtifactsPage
from app.ui.pages.dashboard import DashboardPage
from app.ui.pages.datasets import DatasetsPage
from app.ui.pages.diagnostics import DiagnosticsPage
from app.ui.pages.evaluation import EvaluationPage
from app.ui.pages.experiments import ExperimentsPage
from app.ui.pages.inference import InferencePage
from app.ui.pages.models import ModelsPage
from app.ui.pages.monitoring import MonitoringPage
from app.ui.pages.projects import ProjectsPage
from app.ui.pages.settings import SettingsPage
from app.ui.pages.training import TrainingPage
from app.ui.sidebar import Sidebar
from app.ui.theme import active_theme, apply_theme
from app.version import APP_DISPLAY_NAME, APP_VERSION


class MainWindow(QMainWindow):
    def __init__(self, context: AppContext) -> None:
        super().__init__()
        self.context = context
        self.setWindowTitle(f"{APP_DISPLAY_NAME} {APP_VERSION}")
        self.setWindowIcon(app_icon())
        self.resize(1380, 860)
        self.setMinimumSize(1060, 680)
        self._pages: dict[str, QWidget] = {}
        self._current = ""
        self._started_jobs: set[str] = set()
        self._refresh_scheduled = False
        self._last_disk_notice = 0.0
        self._settings = QSettings("Furina ML", "Furina-ML Desktop")

        self._build_ui()
        self._build_menu()
        self.notifier = Notifier(self)
        self._connect_events()
        self._restore_geometry()
        self.refresh_projects()
        self.navigate("dashboard")
        self._hardware_timer = QTimer(self)
        self._hardware_timer.setInterval(5000)
        self._hardware_timer.timeout.connect(self._update_hardware_badge)
        self._hardware_timer.timeout.connect(self._check_disk)
        self._hardware_timer.start()
        self._update_hardware_badge()
        self._version_label = QLabel(f"Furina-ML Desktop {APP_VERSION}")
        self._version_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self._version_label)
        self._update_status_bar()

    # -- construction --------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        self.sidebar = Sidebar()
        self.sidebar.navigate.connect(self.navigate)
        root_layout.addWidget(self.sidebar)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        self.header = QFrame()
        theme = active_theme()
        self.header.setStyleSheet(
            f"QFrame#mainHeader {{ background: {theme.surface}; "
            f"border-bottom: 1px solid {theme.border}; }}"
        )
        self.header.setObjectName("mainHeader")
        self.header.setFixedHeight(58)
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(20, 8, 18, 8)
        header_layout.setSpacing(10)
        project_label = QLabel("Project")
        project_label.setObjectName("muted")
        header_layout.addWidget(project_label)
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(240)
        self.project_combo.currentIndexChanged.connect(self._project_selected)
        header_layout.addWidget(self.project_combo)
        self.new_project_button = QPushButton("New project")
        self.new_project_button.setObjectName("ghost")
        self.new_project_button.clicked.connect(self._new_project)
        header_layout.addWidget(self.new_project_button)
        header_layout.addStretch(1)
        self.platform_badge = QLabel("")
        self.platform_badge.setStyleSheet(self._badge_style(theme.info))
        header_layout.addWidget(self.platform_badge)
        self.gpu_badge = QLabel("")
        self.gpu_badge.setStyleSheet(self._badge_style(theme.text_muted))
        header_layout.addWidget(self.gpu_badge)
        right_layout.addWidget(self.header)

        self.stack = QStackedWidget()
        right_layout.addWidget(self.stack, 1)
        root_layout.addWidget(right, 1)
        self.setCentralWidget(root)
        self._update_platform_badge()

    def _badge_style(self, color: str) -> str:
        theme = active_theme()
        return (
            f"color: {color}; background: {theme.surface_alt}; "
            f"border: 1px solid {theme.border}; border-radius: 10px; "
            f"padding: 4px 10px; font-size: 11px; font-weight: 600;"
        )

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        new_project = QAction("&New project", self)
        new_project.setShortcut(QKeySequence("Ctrl+N"))
        new_project.triggered.connect(self._new_project)
        file_menu.addAction(new_project)
        import_action = QAction("&Import dataset", self)
        import_action.setShortcut(QKeySequence("Ctrl+I"))
        import_action.triggered.connect(self._import_dataset)
        file_menu.addAction(import_action)
        train_action = QAction("New &training", self)
        train_action.setShortcut(QKeySequence("Ctrl+T"))
        train_action.triggered.connect(lambda: self.navigate("training"))
        file_menu.addAction(train_action)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("&View")
        for index, (key, label, _icon) in enumerate(
            (
                ("dashboard", "Dashboard", ""),
                ("projects", "Projects", ""),
                ("datasets", "Datasets", ""),
                ("models", "Models", ""),
                ("training", "Training", ""),
                ("experiments", "Experiments", ""),
                ("evaluation", "Evaluation", ""),
                ("inference", "Inference", ""),
                ("artifacts", "Artifacts", ""),
                ("monitoring", "Monitoring", ""),
                ("academy", "Academy", ""),
                ("diagnostics", "Diagnostics", ""),
            )
        ):
            action = QAction(label, self)
            if index < 9:
                action.setShortcut(QKeySequence(f"Ctrl+{index + 1}"))
            action.triggered.connect(lambda _checked=False, page=key: self.navigate(page))
            view_menu.addAction(action)
        settings_action = QAction("&Settings", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))
        settings_action.triggered.connect(lambda: self.navigate("settings"))
        view_menu.addSeparator()
        view_menu.addAction(settings_action)
        collapse = QAction("Toggle &sidebar", self)
        collapse.setShortcut(QKeySequence("Ctrl+B"))
        collapse.triggered.connect(self.sidebar.toggle_collapsed)
        view_menu.addAction(collapse)
        refresh = QAction("&Refresh page", self)
        refresh.setShortcut(QKeySequence("F5"))
        refresh.triggered.connect(self._refresh_current)
        view_menu.addAction(refresh)

        help_menu = self.menuBar().addMenu("&Help")
        help_action = QAction("&Getting started", self)
        help_action.setShortcut(QKeySequence("F1"))
        help_action.triggered.connect(self._show_help)
        help_menu.addAction(help_action)
        diagnostics_action = QAction("&Diagnostics", self)
        diagnostics_action.triggered.connect(lambda: self.navigate("diagnostics"))
        help_menu.addAction(diagnostics_action)
        about_action = QAction("&About Furina-ML", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _connect_events(self) -> None:
        # Provider threads publish on the bus; the bridge queues the message
        # onto the GUI thread before any QWidget/QTimer is touched.
        self._bridge = EventBridge(self.context.events, self)
        self._bridge.project_event.connect(self._on_project_event)
        self._bridge.job_event.connect(self._on_job_event)
        self._bridge.config_event.connect(self._on_config_event)

    # -- navigation ----------------------------------------------------------
    def _create_page(self, key: str) -> QWidget:
        factories = {
            "dashboard": DashboardPage,
            "projects": ProjectsPage,
            "datasets": DatasetsPage,
            "models": ModelsPage,
            "training": TrainingPage,
            "experiments": ExperimentsPage,
            "evaluation": EvaluationPage,
            "inference": InferencePage,
            "artifacts": ArtifactsPage,
            "monitoring": MonitoringPage,
            "academy": AcademyPage,
            "diagnostics": DiagnosticsPage,
            "settings": SettingsPage,
        }
        page = factories[key](self.context)
        if key == "dashboard":
            page.navigate.connect(self.navigate)
            page.new_project_requested.connect(self._new_project)
            page.import_dataset_requested.connect(self._import_dataset)
            page.train_requested.connect(lambda: self.navigate("training"))
            page.connect_server_requested.connect(self._connect_server)
        elif key == "projects":
            page.project_opened.connect(self._project_opened)
        elif key == "training":
            page.open_experiments.connect(lambda: self.navigate("experiments"))
        elif key == "experiments":
            page.evaluate_requested.connect(self._evaluate_experiment)
            page.inference_requested.connect(self._infer_experiment)
        elif key == "models":
            page.evaluate_requested.connect(self._evaluate_model)
            page.inference_requested.connect(self._infer_model)
        elif key == "settings":
            page.theme_changed.connect(self.apply_theme_preference)
        return page

    def navigate(self, key: str) -> None:
        if key == "help":
            self._show_help()
            return
        if key not in self._pages:
            page = self._create_page(key)
            self._pages[key] = page
            self.stack.addWidget(page)
        page = self._pages[key]
        self.stack.setCurrentWidget(page)
        self._current = key
        self.sidebar.set_active(key)
        if hasattr(page, "on_show"):
            page.on_show()
        self._update_status_bar()

    def _refresh_current(self) -> None:
        page = self._pages.get(self._current)
        if page is not None and hasattr(page, "refresh"):
            page.refresh()
        self.refresh_projects()
        self.statusBar().showMessage("Refreshed", 2500)

    def _project_opened(self, project_id: str) -> None:
        self.refresh_projects()
        self.navigate("dashboard")

    def _evaluate_experiment(self, experiment_id: str) -> None:
        self.navigate("evaluation")
        page = self._pages.get("evaluation")
        if page is not None:
            page.select_experiment(experiment_id)

    def _infer_experiment(self, experiment_id: str) -> None:
        self.navigate("inference")
        page = self._pages.get("inference")
        if page is not None:
            page.select_experiment(experiment_id)

    def _evaluate_model(self, model_id: str) -> None:
        self.navigate("evaluation")
        page = self._pages.get("evaluation")
        if page is not None:
            page.select_model(model_id)

    def _infer_model(self, model_id: str) -> None:
        self.navigate("inference")
        page = self._pages.get("inference")
        if page is not None:
            page.select_model(model_id)

    # -- project header ------------------------------------------------------
    def refresh_projects(self) -> None:
        active_id = self.context.active_project.id if self.context.active_project else ""
        try:
            projects = self.context.projects.list()
        except Exception:  # noqa: BLE001
            projects = []
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        self.project_combo.addItem("No project", "")
        for project in projects:
            self.project_combo.addItem(project.name, project.id)
        index = self.project_combo.findData(active_id)
        if index < 0:
            index = 0
            if self.context.active_project is not None:
                self.context.active_project = None
        self.project_combo.setCurrentIndex(index)
        self.project_combo.blockSignals(False)
        self._update_platform_badge()

    def _project_selected(self, _index: int) -> None:
        project_id = str(self.project_combo.currentData() or "")
        if project_id:
            try:
                self.context.select_project(project_id)
            except ProjectError as exc:
                QMessageBox.warning(self, "Could not open project", str(exc))
                return
        else:
            self.context.set_active_project(None)
        self._refresh_all_pages()

    def _refresh_all_pages(self) -> None:
        for key, page in self._pages.items():
            if key == "settings":
                continue
            if hasattr(page, "refresh"):
                try:
                    page.refresh()
                except Exception:  # noqa: BLE001 - one page must not break navigation
                    pass
        self._update_platform_badge()

    # -- events --------------------------------------------------------------
    def _on_project_event(self, payload: dict[str, Any]) -> None:
        self.refresh_projects()

    def _on_config_event(self, payload: dict[str, Any]) -> None:
        self._update_platform_badge()
        self._update_status_bar()
        settings_page = self._pages.get("settings")
        if settings_page is not None and hasattr(settings_page, "refresh"):
            # Settings itself triggered the event; avoid resetting an open editor.
            pass

    def _on_job_event(self, payload: dict[str, Any]) -> None:
        job_id = str(payload.get("job_id") or "")
        state = str(payload.get("state") or "")
        message = str(payload.get("message") or "")
        if state == "preparing" and job_id not in self._started_jobs:
            self._started_jobs.add(job_id)
            self.notifier.notify(
                "started", "Training started", str(payload.get("name") or job_id)
            )
        note = str(payload.get("notify") or "")
        if note in ("completed", "failed", "cancelled"):
            titles = {
                "completed": "Training completed",
                "failed": "Training failed",
                "cancelled": "Training cancelled",
            }
            self.notifier.notify(
                note,
                titles.get(note, "Training update"),
                f"{payload.get('name') or job_id} — {message}",
            )
            self._started_jobs.discard(job_id)
        if message:
            self.statusBar().showMessage(message, 4000)
        if not self._refresh_scheduled:
            self._refresh_scheduled = True
            QTimer.singleShot(400, self._refresh_after_job)

    def _refresh_after_job(self) -> None:
        self._refresh_scheduled = False
        page = self._pages.get(self._current)
        if page is not None and hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception:  # noqa: BLE001
                pass

    # -- badges / status -----------------------------------------------------
    def _update_platform_badge(self) -> None:
        mode = self.context.config.platform()
        server = self.context.config.active_server()
        text = {"local": "Local only", "remote": "Remote", "hybrid": "Hybrid"}.get(
            mode, mode.title()
        )
        if mode in ("remote", "hybrid") and server is not None:
            text += f" · {server.name}"
        self.platform_badge.setText(text)
        theme = active_theme()
        color = theme.info if mode == "remote" else theme.accent
        self.platform_badge.setStyleSheet(self._badge_style(color))
        self.header.setStyleSheet(
            f"QFrame#mainHeader {{ background: {theme.surface}; "
            f"border-bottom: 1px solid {theme.border}; }}"
        )
        self.sidebar.refresh_theme()

    def _update_hardware_badge(self) -> None:
        try:
            info = snapshot(self.context.config.workspace_path)
            if info.gpus:
                gpu = info.gpus[0]
                text = (
                    f"GPU {gpu.utilization_percent or 0}% · "
                    f"{gpu.memory_used_mb / 1024:.1f}/{gpu.memory_total_mb / 1024:.1f} GB"
                )
                color = active_theme().success
            else:
                text = f"CPU only · {info.cpu_cores} cores"
                color = active_theme().warning
        except Exception:  # noqa: BLE001
            text = "Hardware unavailable"
            color = active_theme().danger
        self.gpu_badge.setText(text)
        self.gpu_badge.setStyleSheet(self._badge_style(color))

    def _update_status_bar(self) -> None:
        provider = (
            "Local + remote"
            if self.context.config.platform() == "hybrid"
            else self.context.config.platform().title()
        )
        page = self._current.title() if self._current else "Dashboard"
        self.statusBar().showMessage(f"{page} · {provider}")

    def _check_disk(self) -> None:
        try:
            total, used, free = disk_usage(self.context.config.workspace_path)
        except Exception:  # noqa: BLE001
            return
        if not total:
            return
        percent = 100.0 * used / total
        now = datetime.now().timestamp()
        if percent >= 92 and now - self._last_disk_notice > 1800:
            self._last_disk_notice = now
            self.notifier.notify(
                "disk",
                "Low disk space",
                f"{free / (1024 ** 3):.1f} GB free in the workspace filesystem. "
                "Training artifacts may fail to save.",
            )

    # -- actions -------------------------------------------------------------
    def _new_project(self) -> None:
        project = create_project(self.context.projects, self)
        if project is None:
            return
        self.context.set_active_project(project)
        self.refresh_projects()
        self._refresh_all_pages()
        self.navigate("dashboard")
        self.statusBar().showMessage(f"Created project {project.name}", 5000)

    def _import_dataset(self) -> None:
        if self.context.active_project is None:
            QMessageBox.information(
                self,
                "No project",
                "Create or open a project before importing a dataset.",
            )
            self.navigate("projects")
            return
        self.navigate("datasets")
        page = self._pages.get("datasets")
        if page is not None and hasattr(page, "trigger_import"):
            page.trigger_import()

    def _connect_server(self) -> None:
        self.navigate("settings")
        page = self._pages.get("settings")
        if page is not None and hasattr(page, "show_servers"):
            page.show_servers()

    def apply_theme_preference(self, mode: str) -> None:
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, mode)
        self.sidebar.refresh_theme()
        self._update_platform_badge()
        self._update_hardware_badge()
        self._version_label = QLabel(f"Furina-ML Desktop {APP_VERSION}")
        self._version_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self._version_label)
        self._update_status_bar()
        self.header.setStyleSheet(
            f"QFrame#mainHeader {{ background: {active_theme().surface}; "
            f"border-bottom: 1px solid {active_theme().border}; }}"
        )
        for page in self._pages.values():
            if hasattr(page, "refresh"):
                try:
                    page.refresh()
                except Exception:  # noqa: BLE001
                    pass

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "Getting started",
            "<h3>Furina-ML Desktop</h3>"
            "<p><b>1. Create a project.</b> Projects keep datasets, experiments, models and "
            "artifacts together.</p>"
            "<p><b>2. Import a dataset.</b> CSV, TSV, JSON, JSONL, Parquet and .txt are "
            "supported by the built-in tabular engine.</p>"
            "<p><b>3. Choose a target and features.</b> The profile marks columns that are "
            "suitable targets.</p>"
            "<p><b>4. Configure and start training.</b> Check the readiness estimate, then "
            "watch progress and logs.</p>"
            "<p><b>5. Evaluate, compare and register a model.</b> Run the inference "
            "playground with the schema-driven form.</p>"
            "<p>Remote servers can be added in <b>Settings → Servers</b>. Everything local "
            "keeps working without internet.</p>"
            "<p><b>Shortcuts:</b> Ctrl+N new project · Ctrl+I import · Ctrl+T training · "
            "F5 refresh · F1 help</p>",
        )

    def _show_about(self) -> None:
        from app.local.runtime import runtime_summary

        summary = runtime_summary()
        server = self.context.config.active_server()
        QMessageBox.about(
            self,
            "About Furina-ML Desktop",
            f"<h3>{APP_DISPLAY_NAME} {APP_VERSION}</h3>"
            "<p>A native PyQt6 workstation for the Furina-ML platform.</p>"
            f"<p><b>Platform mode:</b> {self.context.config.platform()}<br>"
            f"<b>Workspace:</b> {self.context.config.workspace_path}<br>"
            f"<b>Python:</b> {summary.get('python')}<br>"
            f"<b>scikit-learn:</b> {summary.get('sklearn') or 'missing'}<br>"
            f"<b>Server:</b> {server.base_url if server else 'none'}</p>"
            "<p>Shared core: <code>core.ml</code> — the same trainer, registry and "
            "dataset code the Django backend runs.</p>"
            "<p>Credentials are stored in the OS keychain when available. Training logs "
            "never include API tokens or passwords.</p>",
        )

    # -- window lifecycle ----------------------------------------------------
    def _restore_geometry(self) -> None:
        geometry = self._settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            screen = QApplication.primaryScreen()
            if screen is not None:
                available = screen.availableGeometry()
                self.move(
                    available.center().x() - self.width() // 2,
                    available.center().y() - self.height() // 2,
                )

    def _active_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        if self.context.active_project is not None:
            projects = [self.context.active_project]
        else:
            projects = self.context.projects.list()
        for project in projects:
            try:
                jobs.extend(ExperimentStore(project).active())
            except Exception:  # noqa: BLE001
                continue
        return jobs

    def closeEvent(self, event) -> None:  # noqa: N802
        active = self._active_jobs()
        if active:
            message = QMessageBox(self)
            message.setWindowTitle("Quit with active jobs?")
            message.setIcon(QMessageBox.Icon.Warning)
            message.setText(
                f"{len(active)} training job(s) are still active.\n\n"
                "Quitting stops local fits. Their records are marked interrupted on the "
                "next launch, and a saved checkpoint (when one exists) remains usable. "
                "Remote requests may keep running on the server."
            )
            message.setStandardButtons(
                QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes
            )
            message.button(QMessageBox.StandardButton.Yes).setText("Quit anyway")
            if message.exec() != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._hardware_timer.stop()
        self.notifier.dispose()
        self.context.shutdown()
        event.accept()
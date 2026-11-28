"""F10–F11 — Experiment tracking, details and comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.services.experiments import ExperimentStore, primary_metric
from app.services.models import ModelError, ModelService
from app.services.projects import ProjectError
from app.ui.dialogs.compare_dialog import CompareDialog
from app.ui.pages.base import BasePage, content_layout
from app.ui.theme import active_theme
from app.ui.widgets.common import (
    Card,
    EmptyState,
    InfoBanner,
    KeyValueRow,
    PageHeader,
    make_table,
    set_column_colors,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


class ExperimentsPage(BasePage):
    evaluate_requested = pyqtSignal(str)
    inference_requested = pyqtSignal(str)

    def _build(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._selected: dict[str, Any] | None = None
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Experiments", "Every fit, its configuration, metrics and artifact."
        )
        header_layout.addWidget(self.page_header, 1)
        self.compare_button = QPushButton("Compare selected")
        self.compare_button.clicked.connect(self._compare)
        header_layout.addWidget(self.compare_button)
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh)
        header_layout.addWidget(refresh_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Experiments are recorded per project. Open a project to see its history.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.table = make_table(
            ["Experiment", "Model", "Status", "Metric", "Duration"]
        )
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda _index: self._open_folder())
        left_layout.addWidget(self.table, 1)
        self.empty = EmptyState(
            "No experiments yet",
            "Configure and start a training run. It appears here with its metrics and artifact.",
            action="Go to training",
        )
        self.empty.button.clicked.connect(lambda: self._navigate("training"))
        left_layout.addWidget(self.empty)
        splitter.addWidget(left)

        detail = Card()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(18, 16, 18, 16)
        detail_layout.setSpacing(9)
        self.detail_title = QLabel("Select an experiment")
        self.detail_title.setObjectName("sectionTitle")
        self.detail_title.setWordWrap(True)
        detail_layout.addWidget(self.detail_title)
        self.tabs = QTabWidget()
        overview = QWidget()
        overview_layout = QVBoxLayout(overview)
        overview_layout.setContentsMargins(10, 10, 10, 10)
        overview_layout.setSpacing(4)
        self.info: dict[str, KeyValueRow] = {}
        for key, label in (
            ("id", "Experiment id"),
            ("dataset", "Dataset"),
            ("provider", "Provider"),
            ("state", "State"),
            ("duration", "Duration"),
            ("created", "Created"),
            ("algorithm", "Algorithm"),
            ("artifact", "Artifact"),
            ("remote", "Remote run"),
        ):
            row = KeyValueRow(label)
            self.info[key] = row
            overview_layout.addWidget(row)
        overview_layout.addStretch(1)
        self.tabs.addTab(overview, "Overview")
        metrics_page = QWidget()
        metrics_layout = QVBoxLayout(metrics_page)
        metrics_layout.setContentsMargins(10, 10, 10, 10)
        self.metrics_table = make_table(["Metric", "Test", "Train"], sortable=False)
        metrics_layout.addWidget(self.metrics_table)
        self.warnings = InfoBanner("Warnings", "", severity="warning")
        self.warnings.setVisible(False)
        metrics_layout.addWidget(self.warnings)
        self.error = InfoBanner("Error", "", severity="danger")
        self.error.setVisible(False)
        metrics_layout.addWidget(self.error)
        metrics_layout.addStretch(1)
        self.tabs.addTab(metrics_page, "Metrics")
        diagnostics = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics)
        diagnostics_layout.setContentsMargins(10, 10, 10, 10)
        confusion_label = QLabel("Confusion matrix")
        confusion_label.setObjectName("sectionTitle")
        diagnostics_layout.addWidget(confusion_label)
        self.confusion = make_table([""], sortable=False)
        diagnostics_layout.addWidget(self.confusion)
        per_class_label = QLabel("Per-class report")
        per_class_label.setObjectName("sectionTitle")
        diagnostics_layout.addWidget(per_class_label)
        self.per_class = make_table(
            ["Class", "Precision", "Recall", "F1", "Support"], sortable=False
        )
        diagnostics_layout.addWidget(self.per_class)
        diagnostics_layout.addStretch(1)
        self.tabs.addTab(diagnostics, "Diagnostics")
        config_page = QWidget()
        config_layout = QVBoxLayout(config_page)
        config_layout.setContentsMargins(10, 10, 10, 10)
        from PyQt6.QtWidgets import QPlainTextEdit

        self.config_view = QPlainTextEdit()
        self.config_view.setReadOnly(True)
        config_layout.addWidget(self.config_view)
        self.tabs.addTab(config_page, "Configuration")
        detail_layout.addWidget(self.tabs, 1)
        actions = QGridLayout()
        actions.setSpacing(6)
        self.register_button = QPushButton("Register model")
        self.register_button.clicked.connect(self._register)
        actions.addWidget(self.register_button, 0, 0)
        self.export_button = QPushButton("Export model")
        self.export_button.clicked.connect(self._export)
        actions.addWidget(self.export_button, 0, 1)
        self.evaluate_button = QPushButton("Evaluate")
        self.evaluate_button.clicked.connect(self._evaluate)
        actions.addWidget(self.evaluate_button, 0, 2)
        self.infer_button = QPushButton("Inference")
        self.infer_button.clicked.connect(self._infer)
        actions.addWidget(self.infer_button, 1, 0)
        self.download_button = QPushButton("Download remote")
        self.download_button.clicked.connect(self._download)
        actions.addWidget(self.download_button, 1, 1)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.delete_button, 1, 2)
        detail_layout.addLayout(actions)
        self.folder_button = QPushButton("Open experiment folder")
        self.folder_button.clicked.connect(self._open_folder)
        detail_layout.addWidget(self.folder_button)
        self._set_actions(False)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([610, 520])
        layout.addWidget(splitter, 1)
        self.no_project.button.clicked.connect(lambda: self._navigate("projects"))

    def _navigate(self, page: str) -> None:
        window = self.window()
        if hasattr(window, "navigate"):
            window.navigate(page)

    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.table.setVisible(project is not None)
        self.compare_button.setEnabled(project is not None)
        if project is None:
            return
        try:
            self._records = ExperimentStore(project).list()
        except Exception as exc:  # noqa: BLE001
            self._records = []
            QMessageBox.warning(self, "Could not read experiments", str(exc))
        current_id = str((self._selected or {}).get("id") or "")
        rows = []
        colors = []
        theme = active_theme()
        for record in self._records:
            metric_name, metric_value = primary_metric(record)
            rows.append(
                (
                    str(record.get("name") or record.get("id")),
                    str((record.get("config") or {}).get("algorithm") or "—"),
                    str(record.get("state_label") or record.get("state")),
                    f"{metric_name} {metric_value:.4f}"
                    if metric_name and metric_value is not None
                    else "—",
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
                if state not in ("cancelled",)
                else theme.info
            )
        set_table_rows(
            self.table,
            rows,
            data=[record.get("id") for record in self._records],
        )
        set_column_colors(self.table, 3, colors)
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if not rows:
            self._selected = None
            self._render(None)
            return
        target_row = 0
        for index, record in enumerate(self._records):
            if record.get("id") == current_id:
                target_row = index
                break
        self.table.blockSignals(True)
        self.table.selectRow(target_row)
        self.table.blockSignals(False)
        self._selection_changed()

    def _current(self) -> dict[str, Any] | None:
        from app.ui.widgets.common import selected_row_data

        experiment_id = selected_row_data(self.table)
        return next(
            (record for record in self._records if record.get("id") == experiment_id),
            None,
        )

    def _selection_changed(self) -> None:
        self._selected = self._current()
        self._render(self._selected)

    def _render(self, record: dict[str, Any] | None) -> None:
        self._set_actions(record is not None)
        if record is None:
            self.detail_title.setText("Select an experiment")
            self.config_view.setPlainText("")
            return
        self.detail_title.setText(str(record.get("name") or record.get("id")))
        config = record.get("config") or {}
        artifact = ExperimentStore(self.context.active_project).artifact_path(record)
        self.info["id"].set_value(str(record.get("id")))
        self.info["dataset"].set_value(str(record.get("dataset_name") or "—"))
        provider = str(record.get("provider") or "local")
        if record.get("server_name"):
            provider += f" · {record.get('server_name')}"
        self.info["provider"].set_value(provider)
        self.info["state"].set_value(str(record.get("state_label") or record.get("state")))
        self.info["duration"].set_value(_duration(record.get("duration_seconds")))
        self.info["created"].set_value(str(record.get("created_at") or "")[:19].replace("T", " "))
        self.info["algorithm"].set_value(str(config.get("algorithm") or "—"))
        self.info["artifact"].set_value(str(artifact) if artifact.is_file() else "Not downloaded / not available")
        self.info["remote"].set_value(str(record.get("remote_run_id") or "—"))
        metrics = record.get("metrics") or {}
        train_metrics = record.get("train_metrics") or {}
        names = list(dict.fromkeys([*metrics.keys(), *train_metrics.keys()]))
        set_table_rows(
            self.metrics_table,
            [
                (name, _metric(metrics.get(name)), _metric(train_metrics.get(name)))
                for name in names
            ],
        )
        warnings = record.get("warnings") or []
        self.warnings.setVisible(bool(warnings))
        self.warnings.message.setText("\n".join(str(item) for item in warnings))
        error = str(record.get("error") or "")
        self.error.setVisible(bool(error))
        self.error.message.setText(
            error
            + (
                f"\n\nSuggested action: {record.get('suggested_action')}"
                if record.get("suggested_action")
                else ""
            )
        )
        confusion = record.get("confusion_matrix")
        if isinstance(confusion, dict) and confusion.get("labels"):
            labels = [str(label) for label in confusion["labels"]]
            matrix = confusion.get("matrix") or []
            self.confusion.clear()
            self.confusion.setColumnCount(len(labels) + 1)
            self.confusion.setHorizontalHeaderLabels(["actual ↓ / predicted →", *labels])
            self.confusion.setRowCount(len(labels))
            from PyQt6.QtWidgets import QTableWidgetItem

            for row_index, label in enumerate(labels):
                self.confusion.setItem(row_index, 0, QTableWidgetItem(label))
                for column_index, value in enumerate(
                    matrix[row_index] if row_index < len(matrix) else []
                ):
                    self.confusion.setItem(
                        row_index, column_index + 1, QTableWidgetItem(str(value))
                    )
            self.confusion.resizeColumnsToContents()
        else:
            self.confusion.clear()
            self.confusion.setRowCount(0)
            self.confusion.setColumnCount(1)
            self.confusion.setHorizontalHeaderLabels(["No confusion matrix for this task"])
        per_class = record.get("per_class") or []
        set_table_rows(
            self.per_class,
            [
                (
                    str(item.get("label")),
                    _metric(item.get("precision")),
                    _metric(item.get("recall")),
                    _metric(item.get("f1")),
                    str(item.get("support")),
                )
                for item in per_class
            ],
        )
        payload = {
            "request": config,
            "effective_hyperparameters": record.get("effective_hyperparameters"),
            "state_history": record.get("state_history"),
            "technical_details": record.get("technical_details"),
        }
        self.config_view.setPlainText(json.dumps(payload, indent=2, default=str))
        self.register_button.setEnabled(artifact.is_file())
        self.export_button.setEnabled(artifact.is_file())
        self.download_button.setVisible(provider.startswith("remote"))
        self.evaluate_button.setEnabled(artifact.is_file())
        self.infer_button.setEnabled(artifact.is_file())
        self.download_button.setEnabled(bool(record.get("remote_run_id")))
        self.folder_button.setEnabled(True)

    def _set_actions(self, enabled: bool) -> None:
        for button in (
            self.register_button,
            self.export_button,
            self.evaluate_button,
            self.infer_button,
            self.delete_button,
            self.folder_button,
        ):
            button.setEnabled(enabled)
        if not enabled:
            self.download_button.setEnabled(False)

    # -- actions -------------------------------------------------------------
    def _register(self) -> None:
        record = self._selected
        if record is None:
            return
        try:
            model = ModelService(self.context.require_project()).register_experiment(record)
        except ModelError as exc:
            QMessageBox.warning(self, "Could not register model", str(exc))
            return
        QMessageBox.information(
            self,
            "Model registered",
            f"{model['name']} is now in the project's model catalog:\n{model['path']}",
        )
        self.status("Model registered")

    def _export(self) -> None:
        record = self._selected
        if record is None:
            return
        artifact = ExperimentStore(self.context.require_project()).artifact_path(record)
        if not artifact.is_file():
            QMessageBox.information(self, "No artifact", "This experiment has no saved model.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export model", artifact.name, "Furina model (*.joblib)"
        )
        if not path:
            return
        try:
            from shutil import copy2

            copy2(artifact, path)
            self.status(f"Model exported to {path}")
        except OSError as exc:
            QMessageBox.warning(self, "Could not export", str(exc))

    def _download(self) -> None:
        record = self._selected
        if record is None:
            return
        try:
            provider = self.context.remote_provider(str(record.get("server_id") or ""))
        except ProjectError as exc:
            QMessageBox.warning(self, "No remote server", str(exc))
            return
        destination = ExperimentStore(self.context.require_project()).artifact_path(record)
        worker = FunctionWorker(provider.download_artifact, str(record.get("id")), destination)

        def done(path: object) -> None:
            self.refresh()
            self.status(f"Downloaded model to {path}")

        def failed(message: str, _details: str) -> None:
            QMessageBox.warning(self, "Download failed", message)

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _evaluate(self) -> None:
        if self._selected is not None:
            self.evaluate_requested.emit(str(self._selected.get("id")))

    def _infer(self) -> None:
        if self._selected is not None:
            self.inference_requested.emit(str(self._selected.get("id")))

    def _open_folder(self) -> None:
        record = self._selected
        if record is None or self.context.active_project is None:
            return
        directory = ExperimentStore(self.context.active_project).experiment_dir(record)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def _compare(self) -> None:
        ids = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item is not None:
                experiment_id = item.data(Qt.ItemDataRole.UserRole)
                if experiment_id and experiment_id not in ids:
                    ids.append(experiment_id)
        if len(ids) < 2:
            QMessageBox.information(
                self,
                "Select experiments",
                "Select at least two experiments (Ctrl-click or Shift-click) to compare.",
            )
            return
        records = [
            record for experiment_id in ids for record in self._records
            if record.get("id") == experiment_id
        ]
        store = ExperimentStore(self.context.require_project())
        dialog = CompareDialog(store.compare(records), self)
        dialog.exec()

    def _delete(self) -> None:
        record = self._selected
        if record is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete experiment?",
            f"Delete '{record.get('name')}' and its local artifact/logs?\n\n"
            "A remote server keeps its own run; only the desktop copy is removed.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            ExperimentStore(self.context.require_project()).delete(record, confirmed=True)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not delete experiment", str(exc))
            return
        self._selected = None
        self.refresh()
        self.status("Experiment deleted")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()


def _metric(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"


def _duration(seconds: Any) -> str:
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
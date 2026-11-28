"""F4 — Model catalog for registered and experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.services.models import ModelError, ModelService
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import (
    Card,
    EmptyState,
    KeyValueRow,
    PageHeader,
    make_table,
    selected_row_data,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


class ModelsPage(BasePage):
    evaluate_requested = pyqtSignal(str)
    inference_requested = pyqtSignal(str)

    def _build(self) -> None:
        self._models: list[dict[str, Any]] = []
        self._selected: dict[str, Any] | None = None
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Models", "Registered artifacts and models produced by experiments."
        )
        header_layout.addWidget(self.page_header, 1)
        self.import_button = QPushButton("Import model")
        self.import_button.setObjectName("primary")
        self.import_button.clicked.connect(self._import)
        header_layout.addWidget(self.import_button)
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh)
        header_layout.addWidget(refresh_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Models are catalogued per project. Open a project to browse its artifacts.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.table = make_table(["Model", "Source", "Task", "Algorithm"])
        self.table.itemSelectionChanged.connect(self._selection_changed)
        left_layout.addWidget(self.table)
        self.empty = EmptyState(
            "No models yet",
            "Complete a training run, then register it here, or import a .joblib artifact.",
            action="Go to training",
        )
        self.empty.button.clicked.connect(self._go_training)
        left_layout.addWidget(self.empty)
        splitter.addWidget(left)

        detail = Card()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(18, 16, 18, 16)
        detail_layout.setSpacing(8)
        self.detail_title = QLabel("Select a model")
        self.detail_title.setObjectName("sectionTitle")
        self.detail_title.setWordWrap(True)
        detail_layout.addWidget(self.detail_title)
        self.info: dict[str, KeyValueRow] = {}
        for key, label in (
            ("source", "Source"),
            ("algorithm", "Algorithm"),
            ("task", "Task"),
            ("target", "Target column"),
            ("features", "Feature columns"),
            ("classes", "Classes"),
            ("sklearn", "scikit-learn version"),
            ("size", "Size"),
            ("created", "Created"),
            ("path", "Path"),
        ):
            row = KeyValueRow(label)
            self.info[key] = row
            detail_layout.addWidget(row)
        metrics_label = QLabel("Reported metrics")
        metrics_label.setObjectName("sectionTitle")
        detail_layout.addWidget(metrics_label)
        self.metrics_table = make_table(["Metric", "Value"], sortable=False)
        self.metrics_table.setMaximumHeight(170)
        detail_layout.addWidget(self.metrics_table)
        actions = QGridLayout()
        actions.setSpacing(6)
        self.evaluate_button = QPushButton("Evaluate")
        self.evaluate_button.clicked.connect(self._evaluate)
        actions.addWidget(self.evaluate_button, 0, 0)
        self.infer_button = QPushButton("Inference")
        self.infer_button.clicked.connect(self._infer)
        actions.addWidget(self.infer_button, 0, 1)
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self._export)
        actions.addWidget(self.export_button, 0, 2)
        self.folder_button = QPushButton("Show file")
        self.folder_button.clicked.connect(self._reveal)
        actions.addWidget(self.folder_button, 1, 0)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.delete_button, 1, 2)
        detail_layout.addLayout(actions)
        detail_layout.addStretch(1)
        self._set_actions(False)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([570, 550])
        self.splitter = splitter
        layout.addWidget(splitter, 1)
        self.no_project.button.clicked.connect(
            lambda: self.window().navigate("projects")
            if hasattr(self.window(), "navigate")
            else None
        )

    def _go_training(self) -> None:
        window = self.window()
        if hasattr(window, "navigate"):
            window.navigate("training")

    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.table.setVisible(project is not None)
        self.splitter.setVisible(project is not None)
        self.import_button.setEnabled(project is not None)
        if project is None:
            return
        try:
            self._models = ModelService(project).list()
        except Exception as exc:  # noqa: BLE001
            self._models = []
            QMessageBox.warning(self, "Could not read models", str(exc))
        current_path = str((self._selected or {}).get("path") or "")
        rows = []
        for model in self._models:
            rows.append(
                (
                    str(model.get("name")),
                    "Registered" if model.get("source") == "registered" else "Experiment",
                    str(model.get("task_type") or "—"),
                    str(model.get("algorithm") or "—"),
                )
            )
        set_table_rows(
            self.table,
            rows,
            data=[model.get("id") for model in self._models],
        )
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if not rows:
            self._render(None)
            return
        target_row = 0
        for index, model in enumerate(self._models):
            if model.get("path") == current_path:
                target_row = index
                break
        self.table.blockSignals(True)
        self.table.selectRow(target_row)
        self.table.blockSignals(False)
        self._selection_changed()

    def _selection_changed(self) -> None:
        model_id = selected_row_data(self.table)
        self._selected = next(
            (model for model in self._models if model.get("id") == model_id), None
        )
        self._render(self._selected)

    def _render(self, model: dict[str, Any] | None) -> None:
        self._set_actions(model is not None)
        if model is None:
            self.detail_title.setText("Select a model")
            for row in self.info.values():
                row.set_value("")
            set_table_rows(self.metrics_table, [])
            return
        self.detail_title.setText(str(model.get("name")))
        self.info["source"].set_value(
            "Registered in this project"
            if model.get("source") == "registered"
            else f"Experiment {model.get('experiment_id')}"
        )
        self.info["algorithm"].set_value(str(model.get("algorithm") or "—"))
        self.info["task"].set_value(str(model.get("task_type") or "—"))
        self.info["target"].set_value(str(model.get("target_column") or "—"))
        self.info["features"].set_value(str(len(model.get("feature_columns") or [])))
        self.info["classes"].set_value(
            ", ".join(str(item) for item in (model.get("classes") or [])[:8]) or "—"
        )
        self.info["sklearn"].set_value(str(model.get("sklearn_version") or "—"))
        self.info["size"].set_value(str(model.get("size_label") or "—"))
        self.info["created"].set_value(str(model.get("created_at") or "")[:19].replace("T", " "))
        self.info["path"].set_value(str(model.get("path") or ""))
        metrics = model.get("metrics") or {}
        set_table_rows(
            self.metrics_table,
            [(name, _metric(value)) for name, value in metrics.items()],
        )
        self.delete_button.setEnabled(model.get("source") == "registered")

    def _set_actions(self, enabled: bool) -> None:
        for button in (
            self.evaluate_button,
            self.infer_button,
            self.export_button,
            self.folder_button,
            self.delete_button,
        ):
            button.setEnabled(enabled)

    # -- actions -------------------------------------------------------------
    def _import(self) -> None:
        project = self.context.active_project
        if project is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import model",
            "",
            "Furina models (*.joblib *.pkl *.pickle);;All files (*)",
        )
        if not path:
            return
        self.import_button.setEnabled(False)
        self.import_button.setText("Validating…")
        service = ModelService(project)
        worker = FunctionWorker(service.import_model, Path(path))

        def done(model: object) -> None:
            self.import_button.setEnabled(True)
            self.import_button.setText("Import model")
            self.refresh()
            if isinstance(model, dict):
                self.status(f"Imported model {model.get('name')}")

        def failed(message: str, _details: str) -> None:
            self.import_button.setEnabled(True)
            self.import_button.setText("Import model")
            QMessageBox.warning(self, "Could not import model", message)

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _evaluate(self) -> None:
        if self._selected is not None:
            self.evaluate_requested.emit(str(self._selected.get("id")))

    def _infer(self) -> None:
        if self._selected is not None:
            self.inference_requested.emit(str(self._selected.get("id")))

    def _export(self) -> None:
        model = self._selected
        if model is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export model", Path(str(model.get("path"))).name, "Furina model (*.joblib)"
        )
        if not path:
            return
        try:
            ModelService(self.context.require_project()).export(model, path)
            self.status(f"Exported to {path}")
        except (ModelError, OSError) as exc:
            QMessageBox.warning(self, "Could not export", str(exc))

    def _reveal(self) -> None:
        model = self._selected
        if model is not None:
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(Path(str(model.get("path"))).parent))
            )

    def _delete(self) -> None:
        model = self._selected
        if model is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete registered model?",
            f"Delete '{model.get('name')}' from the model catalog?\n\n"
            "The experiment that produced it is not affected.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            ModelService(self.context.require_project()).delete(model, confirmed=True)
        except ModelError as exc:
            QMessageBox.warning(self, "Could not delete model", str(exc))
            return
        self.refresh()
        self.status("Model deleted")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()


def _metric(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"
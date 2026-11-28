"""F12 — Evaluation workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import (
    QComboBox,
    QSizePolicy,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.jsonutil import utc_now, write_json
from app.local.evaluation import evaluate
from app.services.datasets import DatasetRecord, DatasetService
from app.services.models import ModelService
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import (
    Card,
    EmptyState,
    InfoBanner,
    PageHeader,
    make_table,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


class EvaluationPage(BasePage):
    def _build(self) -> None:
        self._models: list[dict[str, Any]] = []
        self._datasets: list[DatasetRecord] = []
        self._workers: list[FunctionWorker] = []
        self._result: dict[str, Any] | None = None

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Evaluation",
            "Score a saved model against a labelled dataset without retraining.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.run_button = QPushButton("Run evaluation")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._run)
        header_layout.addWidget(self.run_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Open a project with a trained model and a dataset to evaluate.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        selector = Card()
        selector_layout = QVBoxLayout(selector)
        selector_layout.setContentsMargins(16, 14, 16, 16)
        selector_layout.setSpacing(8)
        row = QHBoxLayout()
        model_label = QLabel("Model")
        model_label.setObjectName("muted")
        row.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        row.addWidget(self.model_combo, 2)
        dataset_label = QLabel("Evaluation dataset")
        dataset_label.setObjectName("muted")
        row.addWidget(dataset_label)
        self.dataset_combo = QComboBox()
        row.addWidget(self.dataset_combo, 2)
        selector_layout.addLayout(row)
        self.hint = QLabel(
            "The dataset must contain the model's target column and every feature column."
        )
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        selector_layout.addWidget(self.hint)
        self.banner = InfoBanner("Result", "", severity="info")
        self.banner.setVisible(False)
        selector_layout.addWidget(self.banner)
        self.result_path = QLabel("")
        self.result_path.setObjectName("faint")
        self.result_path.setWordWrap(True)
        selector_layout.addWidget(self.result_path)
        selector.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(selector)
        self.selector = selector

        self.tabs = QTabWidget()
        metrics_page = QWidget()
        metrics_layout = QVBoxLayout(metrics_page)
        metrics_layout.setContentsMargins(10, 10, 10, 10)
        self.metrics_table = make_table(["Metric", "Value"], sortable=False)
        metrics_layout.addWidget(self.metrics_table)
        self.tabs.addTab(metrics_page, "Metrics")
        confusion_page = QWidget()
        confusion_layout = QVBoxLayout(confusion_page)
        confusion_layout.setContentsMargins(10, 10, 10, 10)
        self.confusion_table = make_table([""], sortable=False)
        confusion_layout.addWidget(self.confusion_table)
        self.tabs.addTab(confusion_page, "Confusion matrix")
        report_page = QWidget()
        report_layout = QVBoxLayout(report_page)
        report_layout.setContentsMargins(10, 10, 10, 10)
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        report_layout.addWidget(self.report_view)
        self.tabs.addTab(report_page, "Report")
        samples_page = QWidget()
        samples_layout = QVBoxLayout(samples_page)
        samples_layout.setContentsMargins(10, 10, 10, 10)
        self.samples_table = make_table(["Actual", "Predicted", "Details"], sortable=False)
        samples_layout.addWidget(self.samples_table)
        self.tabs.addTab(samples_page, "Prediction samples")
        layout.addWidget(self.tabs, 10)
        layout.addStretch(1)
        self._set_result_visible(False)
        self.no_project.button.clicked.connect(
            lambda: self.window().navigate("projects")
            if hasattr(self.window(), "navigate")
            else None
        )

    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.selector.setVisible(project is not None)
        self.run_button.setEnabled(project is not None)
        if project is None:
            return
        current_model = str(self.model_combo.currentData() or "")
        current_dataset = str(self.dataset_combo.currentData() or "")
        try:
            self._models = ModelService(project).list()
            self._datasets = DatasetService(project).list()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not load evaluation inputs", str(exc))
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for model in self._models:
            if not Path(str(model.get("path"))).is_file():
                continue
            self.model_combo.addItem(
                f"{model.get('name')} · {model.get('algorithm') or 'model'}", model.get("id")
            )
        index = self.model_combo.findData(current_model)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for record in self._datasets:
            self.dataset_combo.addItem(
                f"{record.name} · {record.rows:,} rows", record.id
            )
        index = self.dataset_combo.findData(current_dataset)
        if index >= 0:
            self.dataset_combo.setCurrentIndex(index)
        self.dataset_combo.blockSignals(False)
        self._model_changed()

    def _selected_model(self) -> dict[str, Any] | None:
        model_id = str(self.model_combo.currentData() or "")
        return next(
            (model for model in self._models if model.get("id") == model_id), None
        )

    def _model_changed(self) -> None:
        model = self._selected_model()
        if model is None:
            self.hint.setText("Train a model or register one in the Models page first.")
            return
        target = str(model.get("target_column") or "—")
        features = len(model.get("feature_columns") or [])
        self.hint.setText(
            f"Target '{target}' · {features} feature columns · "
            f"{model.get('task_type') or 'unknown task'}. The evaluation dataset must "
            "contain those columns."
        )

    def select_experiment(self, experiment_id: str) -> None:
        self.refresh()
        index = self.model_combo.findData(f"experiment:{experiment_id}")
        if index >= 0:
            self.model_combo.setCurrentIndex(index)

    def select_model(self, model_id: str) -> None:
        self.refresh()
        index = self.model_combo.findData(model_id)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)

    def _run(self) -> None:
        model = self._selected_model()
        dataset_id = str(self.dataset_combo.currentData() or "")
        dataset = next(
            (record for record in self._datasets if record.id == dataset_id), None
        )
        if model is None:
            QMessageBox.information(self, "No model", "Choose a model to evaluate.")
            return
        if dataset is None:
            QMessageBox.information(self, "No dataset", "Choose a labelled dataset.")
            return
        artifact = Path(str(model.get("path")))
        self.run_button.setEnabled(False)
        self.run_button.setText("Evaluating…")
        worker = FunctionWorker(evaluate, artifact, dataset.path)
        worker.succeeded.connect(self._done)
        worker.failed.connect(self._failed)
        start_worker(self, worker)

    def _done(self, result: object) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run evaluation")
        if not isinstance(result, dict):
            return
        self._result = result
        self._set_result_visible(True)
        metrics = result.get("metrics") or {}
        set_table_rows(
            self.metrics_table,
            [(name, _metric(value)) for name, value in metrics.items()],
        )
        confusion = result.get("confusion_matrix")
        if isinstance(confusion, dict) and confusion.get("labels"):
            labels = [str(label) for label in confusion["labels"]]
            matrix = confusion.get("matrix") or []
            self.confusion_table.clear()
            self.confusion_table.setColumnCount(len(labels) + 1)
            self.confusion_table.setHorizontalHeaderLabels(
                ["actual ↓ / predicted →", *labels]
            )
            self.confusion_table.setRowCount(len(labels))
            from PyQt6.QtWidgets import QTableWidgetItem

            for row_index, label in enumerate(labels):
                self.confusion_table.setItem(row_index, 0, QTableWidgetItem(label))
                for column_index, value in enumerate(
                    matrix[row_index] if row_index < len(matrix) else []
                ):
                    self.confusion_table.setItem(
                        row_index, column_index + 1, QTableWidgetItem(str(value))
                    )
            self.confusion_table.resizeColumnsToContents()
        else:
            self.confusion_table.clear()
            self.confusion_table.setColumnCount(1)
            self.confusion_table.setHorizontalHeaderLabels(
                ["No confusion matrix for this task"]
            )
            self.confusion_table.setRowCount(0)
        self.report_view.setPlainText(str(result.get("classification_report") or "—"))
        samples = result.get("prediction_sample") or []
        set_table_rows(
            self.samples_table,
            [
                (
                    str(item.get("actual")),
                    str(item.get("predicted")),
                    (
                        f"correct · confidence {item.get('confidence', 0):.3f}"
                        if item.get("correct")
                        else f"incorrect · confidence {item.get('confidence', 0):.3f}"
                        if "confidence" in item
                        else f"error {item.get('error', 0):.4f}"
                    ),
                )
                for item in samples
            ],
        )
        warnings = result.get("warnings") or []
        self.banner.setVisible(bool(warnings))
        self.banner.message.setText("\n".join(str(item) for item in warnings))
        self.banner.setVisible(bool(warnings))
        payload = dict(result)
        payload["created_at"] = utc_now()
        payload["model"] = self.model_combo.currentText()
        payload["dataset"] = self.dataset_combo.currentText()
        try:
            directory = Path(self.context.require_project().artifacts_dir) / "evaluations"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"evaluation-{payload['created_at'].replace(':', '')}.json"
            write_json(path, payload)
            self.result_path.setText(f"Saved to {path}")
        except OSError as exc:
            self.result_path.setText(f"Result could not be saved: {exc}")
        self.status("Evaluation completed")

    def _failed(self, message: str, _details: str) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run evaluation")
        QMessageBox.warning(self, "Evaluation failed", message)

    def _set_result_visible(self, visible: bool) -> None:
        self.tabs.setVisible(visible)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()


def _metric(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"
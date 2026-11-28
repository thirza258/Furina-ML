"""F13 — Inference playground with a schema-driven input form."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.local.inference import model_input_schema, predict_rows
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


class InferencePage(BasePage):
    def _build(self) -> None:
        self._models: list[dict[str, Any]] = []
        self._fields: dict[str, tuple[str, QWidget]] = {}
        self._schema_generation = 0
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Inference playground",
            "Test a saved model with one row of values. Nothing is retrained.",
        )
        header_layout.addWidget(self.page_header, 1)
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh)
        header_layout.addWidget(refresh_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Inference needs a trained model. Open a project with an experiment or registered model.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        selector = Card()
        selector_layout = QHBoxLayout(selector)
        selector_layout.setContentsMargins(16, 12, 16, 12)
        selector_layout.setSpacing(10)
        model_label = QLabel("Model")
        model_label.setObjectName("muted")
        selector_layout.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        selector_layout.addWidget(self.model_combo, 1)
        self.model_info = QLabel("")
        self.model_info.setObjectName("faint")
        self.model_info.setWordWrap(True)
        selector_layout.addWidget(self.model_info, 1)
        layout.addWidget(selector)
        self.selector = selector

        splitter = QSplitter(Qt.Orientation.Horizontal)
        form_card = Card()
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(18, 16, 18, 16)
        form_layout.setSpacing(9)
        form_title = QLabel("Input values")
        form_title.setObjectName("sectionTitle")
        form_layout.addWidget(form_title)
        self.form_hint = QLabel(
            "Choose a model to load its feature schema. Blank numeric fields are imputed "
            "by the model's preprocessing pipeline."
        )
        self.form_hint.setObjectName("muted")
        self.form_hint.setWordWrap(True)
        form_layout.addWidget(self.form_hint)
        self.form_container = QWidget()
        self.form = QFormLayout(self.form_container)
        self.form.setSpacing(8)
        form_layout.addWidget(self.form_container)
        form_layout.addStretch(1)
        self.run_button = QPushButton("Run inference")
        self.run_button.setObjectName("primary")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._run)
        form_layout.addWidget(self.run_button)
        splitter.addWidget(form_card)

        result_card = Card()
        result_layout = QVBoxLayout(result_card)
        result_layout.setContentsMargins(18, 16, 18, 16)
        result_layout.setSpacing(9)
        result_title = QLabel("Result")
        result_title.setObjectName("sectionTitle")
        result_layout.addWidget(result_title)
        self.result_label = QLabel("No prediction yet")
        self.result_label.setStyleSheet("font-size: 21px; font-weight: 700;")
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)
        self.result_detail = QLabel("")
        self.result_detail.setObjectName("muted")
        self.result_detail.setWordWrap(True)
        result_layout.addWidget(self.result_detail)
        probabilities_label = QLabel("Probabilities")
        probabilities_label.setObjectName("sectionTitle")
        result_layout.addWidget(probabilities_label)
        self.probabilities = make_table(["Class", "Probability"], sortable=False)
        result_layout.addWidget(self.probabilities, 1)
        self.banner = InfoBanner("Model notes", "", severity="info")
        self.banner.setVisible(False)
        result_layout.addWidget(self.banner)
        splitter.addWidget(result_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)
        self.splitter = splitter
        self.no_project.button.clicked.connect(
            lambda: self.window().navigate("projects")
            if hasattr(self.window(), "navigate")
            else None
        )

    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.selector.setVisible(project is not None)
        self.splitter.setVisible(project is not None)
        if project is None:
            return
        current = str(self.model_combo.currentData() or "")
        try:
            self._models = ModelService(project).list()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not read models", str(exc))
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for model in self._models:
            if not Path(str(model.get("path"))).is_file():
                continue
            self.model_combo.addItem(
                f"{model.get('name')} · {model.get('algorithm') or 'model'}", model.get("id")
            )
        index = self.model_combo.findData(current)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self._model_changed()

    def _selected_model(self) -> dict[str, Any] | None:
        model_id = str(self.model_combo.currentData() or "")
        return next(
            (model for model in self._models if model.get("id") == model_id), None
        )

    def _model_changed(self) -> None:
        model = self._selected_model()
        self._clear_form()
        self.result_label.setText("No prediction yet")
        self.result_detail.setText("")
        set_table_rows(self.probabilities, [])
        if model is None:
            self.form_hint.setText("No model is available in this project yet.")
            self.run_button.setEnabled(False)
            return
        self.model_info.setText(
            f"{model.get('task_type') or 'unknown task'} · target "
            f"{model.get('target_column') or '—'} · {model.get('size_label')}"
        )
        self._schema_generation += 1
        generation = self._schema_generation
        self.form_hint.setText("Loading the model's input schema…")
        self.run_button.setEnabled(False)
        worker = FunctionWorker(model_input_schema, Path(str(model.get("path"))))

        def done(schema: object) -> None:
            if generation != self._schema_generation:
                return
            self._build_fields(schema if isinstance(schema, dict) else {})

        def failed(message: str, _details: str) -> None:
            if generation == self._schema_generation:
                self.form_hint.setText(f"Could not load the model: {message}")

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _clear_form(self) -> None:
        while self.form.count():
            item = self.form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._fields.clear()

    def _build_fields(self, schema: dict[str, Any]) -> None:
        self._clear_form()
        input_schema = schema.get("input_schema") or []
        if not input_schema:
            self.form_hint.setText(
                "This artifact has no recorded input schema. Re-train it with this "
                "desktop version to use the playground."
            )
            return
        for field in input_schema:
            name = str(field.get("name") or "")
            if not name:
                continue
            kind = str(field.get("kind") or "categorical")
            options = field.get("options") or []
            if kind == "numeric":
                widget = QLineEdit()
                default = field.get("default")
                widget.setPlaceholderText(
                    "number"
                    + (
                        f" · typical {default:g}"
                        if isinstance(default, (int, float))
                        else ""
                    )
                )
                if isinstance(default, (int, float)):
                    widget.setText(f"{default:g}")
                self._fields[name] = ("numeric", widget)
            elif options:
                widget = QComboBox()
                widget.setEditable(True)
                widget.addItem("")
                for option in options:
                    widget.addItem(str(option), str(option))
                if field.get("default") is not None:
                    index = widget.findData(str(field.get("default")))
                    if index >= 0:
                        widget.setCurrentIndex(index)
                self._fields[name] = ("categorical", widget)
            else:
                widget = QLineEdit()
                widget.setPlaceholderText("value")
                self._fields[name] = ("text", widget)
            label = QLabel(name + (" *" if field.get("required") else ""))
            self.form.addRow(label, widget)
        self.form_hint.setText(
            f"{len(input_schema)} input field(s) · target "
            f"{schema.get('target_column') or '—'} · {schema.get('task_type') or 'task'}"
        )
        self.run_button.setEnabled(True)

    def _values(self) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for name, (kind, widget) in self._fields.items():
            if kind == "categorical":
                value = widget.currentText().strip()  # type: ignore[attr-defined]
            else:
                value = widget.text().strip()  # type: ignore[attr-defined]
            if value == "":
                continue
            if kind == "numeric":
                try:
                    row[name] = float(value)
                except ValueError:
                    row[name] = value
            else:
                row[name] = value
        return row

    def _run(self) -> None:
        model = self._selected_model()
        if model is None:
            return
        row = self._values()
        if not row:
            QMessageBox.information(
                self, "No input", "Fill in at least one field before running inference."
            )
            return
        self.run_button.setEnabled(False)
        self.run_button.setText("Running…")
        worker = FunctionWorker(predict_rows, Path(str(model.get("path"))), [row])
        worker.succeeded.connect(self._done)
        worker.failed.connect(self._failed)
        start_worker(self, worker)

    def _done(self, result: object) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run inference")
        rows = result if isinstance(result, list) else []
        if not rows:
            self.result_label.setText("No prediction")
            return
        item = rows[0] if isinstance(rows[0], dict) else {}
        prediction = item.get("prediction")
        self.result_label.setText(str(prediction))
        probabilities = item.get("probabilities") or []
        if probabilities:
            best = max(
                probabilities,
                key=lambda entry: float(entry.get("probability") or 0),
            )
            self.result_detail.setText(
                f"Most likely: {best.get('label')} · "
                f"confidence {float(best.get('probability') or 0) * 100:.1f}%"
            )
        else:
            self.result_detail.setText(
                "This model does not expose class probabilities; the point prediction is shown."
            )
        set_table_rows(
            self.probabilities,
            [
                (str(entry.get("label")), f"{float(entry.get('probability') or 0) * 100:.2f}%")
                for entry in probabilities
            ],
        )

    def _failed(self, message: str, _details: str) -> None:
        self.run_button.setEnabled(True)
        self.run_button.setText("Run inference")
        QMessageBox.warning(self, "Inference failed", message)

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

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
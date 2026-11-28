"""F5–F9 — Training configuration, hardware readiness and live monitor."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.paths import human_duration
from app.execution.base import ExecutionError, TrainingRequest
from app.local.estimate import estimate_training, recommend_provider
from app.local.gpu import snapshot
from app.services.datasets import DatasetRecord, DatasetService
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectError
from app.ui.pages.base import BasePage, content_layout
from app.ui.theme import active_theme
from app.ui.widgets.common import (
    Card,
    EmptyState,
    InfoBanner,
    LogViewer,
    PageHeader,
    make_table,
    selected_row_data,
    set_column_colors,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker

STATE_COLORS = {
    "completed": "success",
    "failed": "danger",
    "cancelled": "warning",
}


class TrainingPage(BasePage):
    open_experiments = pyqtSignal()

    def _build(self) -> None:
        self._algorithms: list[dict[str, Any]] = []
        self._algorithms_loading = False
        self._datasets: list[DatasetRecord] = []
        self._jobs: list[dict[str, Any]] = []
        self._selected_job_id = ""
        self._last_log_text = ""
        self._param_widgets: dict[str, tuple[str, QWidget]] = {}
        self._hardware_cache: tuple[float, Any] | None = None
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Training",
            "Configure a fit, check the hardware budget and watch it run.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        header_layout.addWidget(self.refresh_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Training runs belong to a project. Open one to choose a dataset and model.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QFrame.Shape.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_content = QWidget()
        form_content_layout = QVBoxLayout(form_content)
        form_content_layout.setContentsMargins(0, 0, 8, 0)
        form_content_layout.setSpacing(12)
        form_card = Card()
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(18, 16, 18, 16)
        form_layout.setSpacing(10)
        title = QLabel("Training configuration")
        title.setObjectName("sectionTitle")
        form_layout.addWidget(title)
        form = QFormLayout()
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self._dataset_changed)
        form.addRow("Dataset", self.dataset_combo)
        self.target_combo = QComboBox()
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        form.addRow("Target column", self.target_combo)
        self.task_combo = QComboBox()
        self.task_combo.addItem("Auto-detect", "auto")
        self.task_combo.addItem("Classification", "classification")
        self.task_combo.addItem("Regression", "regression")
        self.task_combo.currentIndexChanged.connect(self._task_changed)
        form.addRow("Task", self.task_combo)
        features_widget = QWidget()
        features_layout = QVBoxLayout(features_widget)
        features_layout.setContentsMargins(0, 0, 0, 0)
        features_layout.setSpacing(4)
        self.feature_list = QListWidget()
        self.feature_list.setFixedHeight(124)
        self.feature_list.itemChanged.connect(lambda _item: self._update_readiness())
        features_layout.addWidget(self.feature_list)
        feature_buttons = QHBoxLayout()
        all_button = QPushButton("Select all")
        all_button.setObjectName("ghost")
        all_button.clicked.connect(lambda: self._check_all(True))
        none_button = QPushButton("Select none")
        none_button.setObjectName("ghost")
        none_button.clicked.connect(lambda: self._check_all(False))
        feature_buttons.addWidget(all_button)
        feature_buttons.addWidget(none_button)
        feature_buttons.addStretch(1)
        features_layout.addLayout(feature_buttons)
        form.addRow("Features", features_widget)
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItem("Loading algorithms…", "")
        self.algorithm_combo.currentIndexChanged.connect(self._algorithm_changed)
        form.addRow("Algorithm", self.algorithm_combo)
        self.model_note = QLabel("")
        self.model_note.setObjectName("muted")
        self.model_note.setWordWrap(True)
        self.model_note.setVisible(False)
        form.addRow("", self.model_note)
        basic_container = QWidget()
        self.basic_form = QFormLayout(basic_container)
        self.basic_form.setContentsMargins(0, 0, 0, 0)
        self.basic_form.setSpacing(8)
        self.basic_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        form.addRow(basic_container)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Optional experiment name")
        form.addRow("Experiment name", self.name_edit)
        self.test_size = QDoubleSpinBox()
        self.test_size.setRange(0.05, 0.95)
        self.test_size.setSingleStep(0.05)
        self.test_size.setDecimals(2)
        self.test_size.valueChanged.connect(lambda _value: self._update_readiness())
        form.addRow("Test size", self.test_size)
        self.cv_spin = QSpinBox()
        self.cv_spin.setRange(0, 10)
        self.cv_spin.setSpecialValueText("Off")
        self.cv_spin.valueChanged.connect(lambda _value: self._update_readiness())
        form.addRow("CV folds", self.cv_spin)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.valueChanged.connect(lambda _value: self._update_readiness())
        form.addRow("Random seed", self.seed_spin)
        self.scale_check = QCheckBox("Scale numeric features")
        form.addRow("", self.scale_check)
        form_layout.addLayout(form)

        self.advanced_group = QGroupBox("Advanced settings")
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        self.advanced_group.setToolTip(
            "Advanced hyperparameters are optional; defaults come from the shared registry."
        )
        advanced_layout = QVBoxLayout(self.advanced_group)
        self.advanced_container = QWidget()
        container_layout = QVBoxLayout(self.advanced_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(6)
        self.advanced_form = QFormLayout()
        self.advanced_form.setSpacing(8)
        self.advanced_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        container_layout.addLayout(self.advanced_form)
        self.advanced_hint = QLabel(
            "These are passed to the shared Furina ML registry, which validates and "
            "clamps them before fitting."
        )
        self.advanced_hint.setObjectName("muted")
        self.advanced_hint.setWordWrap(True)
        container_layout.addWidget(self.advanced_hint)
        advanced_layout.addWidget(self.advanced_container)
        self.advanced_container.setVisible(False)
        self.advanced_group.toggled.connect(self._toggle_advanced)
        self.advanced_group.setVisible(False)
        self._advanced_count = 0
        form_layout.addWidget(self.advanced_group)

        self.readiness = InfoBanner(
            "Training readiness",
            "Choose a dataset to estimate resources.",
            severity="info",
        )
        form_layout.addWidget(self.readiness)
        provider_row = QHBoxLayout()
        provider_label = QLabel("Run on")
        provider_label.setObjectName("muted")
        provider_row.addWidget(provider_label)
        self.provider_combo = QComboBox()
        self.provider_combo.currentIndexChanged.connect(lambda _index: self._update_readiness())
        provider_row.addWidget(self.provider_combo, 1)
        form_layout.addLayout(provider_row)
        start_row = QHBoxLayout()
        self.start_button = QPushButton("Start training")
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumHeight(38)
        self.start_button.clicked.connect(self._start)
        start_row.addWidget(self.start_button, 1)
        form_layout.addLayout(start_row)
        self.form_note = QLabel(
            "The built-in engine is scikit-learn for tabular data. It trains on CPU; "
            "deep-learning and LLM workloads belong on a remote Furina-ML deployment."
        )
        self.form_note.setObjectName("faint")
        self.form_note.setWordWrap(True)
        form_layout.addWidget(self.form_note)
        form_layout.addStretch(1)
        form_content_layout.addWidget(form_card)
        form_content_layout.addStretch(1)
        form_scroll.setWidget(form_content)
        self.splitter.addWidget(form_scroll)

        monitor = Card()
        monitor_layout = QVBoxLayout(monitor)
        monitor_layout.setContentsMargins(18, 16, 18, 16)
        monitor_layout.setSpacing(9)
        monitor_header = QHBoxLayout()
        monitor_title = QLabel("Training monitor")
        monitor_title.setObjectName("sectionTitle")
        monitor_header.addWidget(monitor_title, 1)
        self.job_combo = QComboBox()
        self.job_combo.setMinimumWidth(210)
        self.job_combo.currentIndexChanged.connect(self._job_selected)
        monitor_header.addWidget(self.job_combo)
        monitor_layout.addLayout(monitor_header)
        self.queue_table = make_table(
            ["Job", "Provider", "State", "Progress"], sortable=False
        )
        self.queue_table.setMaximumHeight(150)
        self.queue_table.itemSelectionChanged.connect(self._queue_selected)
        monitor_layout.addWidget(self.queue_table)
        progress_row = QHBoxLayout()
        self.state_label = QLabel("No job selected")
        self.state_label.setObjectName("sectionTitle")
        progress_row.addWidget(self.state_label, 1)
        self.elapsed_label = QLabel("")
        self.elapsed_label.setObjectName("muted")
        progress_row.addWidget(self.elapsed_label)
        monitor_layout.addLayout(progress_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        monitor_layout.addWidget(self.progress)
        self.message_label = QLabel("Start a training run to see live progress and logs.")
        self.message_label.setObjectName("muted")
        self.message_label.setWordWrap(True)
        monitor_layout.addWidget(self.message_label)
        self.monitor_tabs = QTabWidget()
        self.log_viewer = LogViewer()
        self.monitor_tabs.addTab(self.log_viewer, "Logs")
        metrics_tab = QWidget()
        metrics_layout = QVBoxLayout(metrics_tab)
        metrics_layout.setContentsMargins(10, 10, 10, 10)
        self.metrics_table = make_table(["Metric", "Test", "Train"], sortable=False)
        metrics_layout.addWidget(self.metrics_table)
        self.metrics_note = QLabel(
            "The tabular engine reports metrics after the fit; there is no per-epoch "
            "loss stream to chart."
        )
        self.metrics_note.setObjectName("faint")
        self.metrics_note.setWordWrap(True)
        metrics_layout.addWidget(self.metrics_note)
        self.monitor_tabs.addTab(metrics_tab, "Metrics")
        error_tab = QWidget()
        error_layout = QVBoxLayout(error_tab)
        error_layout.setContentsMargins(10, 10, 10, 10)
        self.error_view = QLabel("No error.")
        self.error_view.setWordWrap(True)
        self.error_view.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        error_layout.addWidget(self.error_view)
        self.error_suggestion = QLabel("")
        self.error_suggestion.setObjectName("muted")
        self.error_suggestion.setWordWrap(True)
        error_layout.addWidget(self.error_suggestion)
        error_layout.addStretch(1)
        self.monitor_tabs.addTab(error_tab, "Failure details")
        monitor_layout.addWidget(self.monitor_tabs, 1)
        actions = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel job")
        self.cancel_button.setObjectName("danger")
        self.cancel_button.setMinimumHeight(30)
        self.cancel_button.clicked.connect(self._cancel)
        self.cancel_button.setEnabled(False)
        actions.addWidget(self.cancel_button)
        retry_button = QPushButton("Retry")
        retry_button.setMinimumHeight(30)
        retry_button.clicked.connect(self._retry)
        actions.addWidget(retry_button)
        duplicate_button = QPushButton("Duplicate configuration")
        duplicate_button.setMinimumHeight(30)
        duplicate_button.clicked.connect(self._duplicate)
        actions.addWidget(duplicate_button)
        open_button = QPushButton("Open experiment")
        open_button.setMinimumHeight(30)
        open_button.clicked.connect(self.open_experiments.emit)
        actions.addWidget(open_button)
        monitor_layout.addLayout(actions)
        self.splitter.addWidget(monitor)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 4)
        self.splitter.setSizes([470, 630])
        layout.addWidget(self.splitter, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(max(500, self.context.config.poll_interval_ms))
        self._timer.timeout.connect(self._poll)
        self.no_project.button.clicked.connect(self._go_projects)

        for combo in (
            self.dataset_combo,
            self.target_combo,
            self.task_combo,
            self.algorithm_combo,
            self.provider_combo,
        ):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(12)
            combo.setMinimumWidth(0)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        defaults = self.context.config.training
        self.test_size.setValue(defaults.test_size)
        self.cv_spin.setValue(defaults.cv_folds)
        self.seed_spin.setValue(defaults.random_state)
        self.scale_check.setChecked(defaults.scale_features)

    # -- loading -------------------------------------------------------------
    def _go_projects(self) -> None:
        window = self.window()
        if hasattr(window, "navigate"):
            window.navigate("projects")

    def refresh(self) -> None:
        project = self.context.active_project
        has_project = project is not None
        self.no_project.setVisible(not has_project)
        self.splitter.setVisible(has_project)
        self.refresh_button.setEnabled(has_project)
        if not has_project:
            return
        self._refresh_datasets()
        self._refresh_providers()
        self._load_algorithms()
        self._refresh_jobs()
        self._update_readiness()

    def _refresh_datasets(self) -> None:
        current_id = str(self.dataset_combo.currentData() or "")
        try:
            self._datasets = DatasetService(self.context.active_project).list()
        except Exception:  # noqa: BLE001
            self._datasets = []
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for record in self._datasets:
            label = f"{record.name} · {record.rows:,} rows" if record.profiled else record.name
            self.dataset_combo.addItem(label, record.id)
        index = self.dataset_combo.findData(current_id)
        if index >= 0:
            self.dataset_combo.setCurrentIndex(index)
        elif self._datasets:
            default = self.context.active_project.default_dataset
            default_index = self.dataset_combo.findData(default)
            self.dataset_combo.setCurrentIndex(max(0, default_index))
        self.dataset_combo.blockSignals(False)
        self._dataset_changed()

    def _record(self) -> DatasetRecord | None:
        dataset_id = str(self.dataset_combo.currentData() or "")
        return next((record for record in self._datasets if record.id == dataset_id), None)

    def _dataset_changed(self) -> None:
        record = self._record()
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        if record is None:
            self.target_combo.blockSignals(False)
            self.feature_list.clear()
            self._update_readiness()
            return
        columns = [str(column.get("name")) for column in record.columns]
        if not columns:
            try:
                frame = DatasetService(self.context.active_project).frame(record)
                columns = [str(column) for column in frame.columns]
            except Exception:  # noqa: BLE001
                columns = []
        suitable = [
            str(column.get("name"))
            for column in record.columns
            if column.get("suitable_as_target")
        ]
        ordered = suitable + [name for name in columns if name not in suitable]
        for name in ordered:
            self.target_combo.addItem(name, name)
        target = record.target or (suitable[0] if suitable else (ordered[0] if ordered else ""))
        index = self.target_combo.findData(target)
        if index >= 0:
            self.target_combo.setCurrentIndex(index)
        self.target_combo.blockSignals(False)
        self._target_changed()

    def _target_changed(self) -> None:
        record = self._record()
        target = str(self.target_combo.currentData() or "")
        self.feature_list.blockSignals(True)
        self.feature_list.clear()
        if record is not None:
            columns = [str(column.get("name")) for column in record.columns]
            if not columns:
                try:
                    frame = DatasetService(self.context.active_project).frame(record)
                    columns = [str(column) for column in frame.columns]
                except Exception:  # noqa: BLE001
                    columns = []
            for name in columns:
                if name == target:
                    continue
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                self.feature_list.addItem(item)
        self.feature_list.blockSignals(False)
        self._update_readiness()

    def _check_all(self, checked: bool) -> None:
        self.feature_list.blockSignals(True)
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for index in range(self.feature_list.count()):
            self.feature_list.item(index).setCheckState(state)
        self.feature_list.blockSignals(False)
        self._update_readiness()

    def _features(self) -> list[str]:
        features = []
        for index in range(self.feature_list.count()):
            item = self.feature_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                features.append(item.text())
        return features

    def _task_changed(self) -> None:
        self._populate_algorithms()

    def _load_algorithms(self) -> None:
        if self._algorithms:
            self._populate_algorithms()
            return
        if self._algorithms_loading:
            return
        try:
            from app.core import shared

            if not shared.shared_core_available():
                self._algorithms = []
                self.algorithm_combo.clear()
                self.algorithm_combo.addItem("Local ML engine unavailable", "")
                return
        except Exception:  # noqa: BLE001
            return
        self._algorithms_loading = True
        worker = FunctionWorker(
            lambda: shared.import_shared("registry").list_algorithms()
        )
        worker.succeeded.connect(self._algorithms_loaded)
        worker.failed.connect(self._algorithms_failed)
        start_worker(self, worker)

    def _algorithms_loaded(self, algorithms: object) -> None:
        self._algorithms_loading = False
        self._algorithms = list(algorithms or []) if isinstance(algorithms, list) else []
        self._populate_algorithms()

    def _algorithms_failed(self, message: str, _details: str) -> None:
        self._algorithms_loading = False
        self.algorithm_combo.clear()
        self.algorithm_combo.addItem("Could not load algorithms", "")
        self.model_note.setText(message)
        self.model_note.setVisible(True)
        self.start_button.setEnabled(False)

    def _populate_algorithms(self) -> None:
        task = str(self.task_combo.currentData())
        current = str(self.algorithm_combo.currentData() or "")
        self.algorithm_combo.blockSignals(True)
        self.algorithm_combo.clear()
        for spec in self._algorithms:
            tasks = spec.get("tasks") or []
            if task != "auto" and task not in tasks:
                continue
            self.algorithm_combo.addItem(str(spec.get("label") or spec.get("key")), spec.get("key"))
        if current:
            index = self.algorithm_combo.findData(current)
            if index >= 0:
                self.algorithm_combo.setCurrentIndex(index)
        elif self.context.config.training.algorithm:
            index = self.algorithm_combo.findData(self.context.config.training.algorithm)
            if index >= 0:
                self.algorithm_combo.setCurrentIndex(index)
        self.algorithm_combo.blockSignals(False)
        self._algorithm_changed()

    def _algorithm_changed(self) -> None:
        key = str(self.algorithm_combo.currentData() or "")
        spec = next((item for item in self._algorithms if item.get("key") == key), None)
        self.model_note.setText(str(spec.get("description") or "") if spec else "")
        self.model_note.setVisible(bool(spec))
        self._rebuild_parameters()
        self._update_readiness()

    def _clear_form(self, layout: QFormLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            child = item.layout()
            if child is not None:
                self._clear_form(child)  # type: ignore[arg-type]

    def _toggle_advanced(self, checked: bool) -> None:
        self.advanced_container.setVisible(checked)

    def _rebuild_parameters(self, *, show_advanced: bool | None = None) -> None:
        self._param_widgets.clear()
        self._clear_form(self.basic_form)
        self._clear_form(self.advanced_form)
        key = str(self.algorithm_combo.currentData() or "")
        if not key:
            self.advanced_group.setVisible(False)
            return
        try:
            from app.core import shared

            registry = shared.import_shared("registry")
            task = str(self.task_combo.currentData())
            spec = registry.get_spec(key, None if task == "auto" else task)
        except Exception:  # noqa: BLE001
            return
        advanced_count = 0
        for parameter in spec.get("hyperparameters") or []:
            is_advanced = bool(parameter.get("advanced"))
            widget = self._parameter_widget(parameter)
            if widget is None:
                continue
            label = str(parameter.get("label") or parameter.get("name"))
            target_form = self.advanced_form if is_advanced else self.basic_form
            target_form.addRow(label, widget)
            if is_advanced:
                advanced_count += 1
            self._param_widgets[str(parameter.get("name"))] = (
                str(parameter.get("type")),
                widget,
            )
        self._advanced_count = advanced_count
        if advanced_count:
            self.advanced_group.setTitle(
                f"Advanced settings · {advanced_count} parameter"
                f"{'s' if advanced_count != 1 else ''}"
            )
        else:
            self.advanced_group.setTitle("Advanced settings")
        self.advanced_group.setVisible(advanced_count > 0)
        self.advanced_container.setVisible(self.advanced_group.isChecked())

    def _parameter_widget(self, parameter: dict[str, Any]) -> QWidget | None:
        kind = str(parameter.get("type") or "text")
        default = parameter.get("default")
        if kind == "int":
            widget = QSpinBox()
            widget.setRange(
                int(parameter.get("min") if parameter.get("min") is not None else -2_147_483_648),
                int(parameter.get("max") if parameter.get("max") is not None else 2_147_483_647),
            )
            if parameter.get("step"):
                widget.setSingleStep(max(1, int(parameter.get("step"))))
            if default is not None:
                widget.setValue(int(default))
            widget.valueChanged.connect(lambda _value: self._update_readiness())
            return widget
        if kind == "float":
            widget = QDoubleSpinBox()
            widget.setDecimals(6)
            widget.setRange(
                float(parameter.get("min") if parameter.get("min") is not None else -1e12),
                float(parameter.get("max") if parameter.get("max") is not None else 1e12),
            )
            if parameter.get("step"):
                widget.setSingleStep(float(parameter.get("step")))
            if default is not None:
                widget.setValue(float(default))
            widget.valueChanged.connect(lambda _value: self._update_readiness())
            return widget
        if kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(default))
            return widget
        if kind == "select":
            widget = QComboBox()
            for option in parameter.get("options") or []:
                widget.addItem(str(option.get("label") or option.get("value")), option.get("value"))
            if default is not None:
                index = widget.findData(default)
                if index >= 0:
                    widget.setCurrentIndex(index)
            return widget
        widget = QLineEdit()
        if default is not None:
            widget.setText(str(default))
        return widget

    def _hyperparameters(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, (kind, widget) in self._param_widgets.items():
            if kind == "int":
                values[name] = int(widget.value())  # type: ignore[attr-defined]
            elif kind == "float":
                values[name] = float(widget.value())  # type: ignore[attr-defined]
            elif kind == "bool":
                values[name] = bool(widget.isChecked())
            elif kind == "select":
                values[name] = widget.currentData()  # type: ignore[attr-defined]
            else:
                text = widget.text().strip()  # type: ignore[attr-defined]
                if text:
                    values[name] = text
        return values

    # -- providers / readiness ----------------------------------------------
    def _refresh_providers(self) -> None:
        current = self.provider_combo.currentData()
        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        local_allowed = self.context.local_allowed()
        servers = self.context.servers()
        if self.context.config.platform() == "hybrid" and local_allowed and servers:
            self.provider_combo.addItem("Automatic (recommended)", ("auto", ""))
        if local_allowed:
            self.provider_combo.addItem("Local machine", ("local", ""))
        for server in servers:
            self.provider_combo.addItem(f"Remote · {server.name}", ("remote", server.id))
        if not self.provider_combo.count():
            self.provider_combo.addItem("No execution provider is enabled", ("none", ""))
        if current:
            index = self.provider_combo.findData(current)
            if index >= 0:
                self.provider_combo.setCurrentIndex(index)
        self.provider_combo.blockSignals(False)

    def _hardware(self):
        now = time.time()
        if self._hardware_cache and now - self._hardware_cache[0] < 5:
            return self._hardware_cache[1]
        info = snapshot(self.context.config.workspace_path)
        self._hardware_cache = (now, info)
        return info

    def _provider_choice(self) -> tuple[str, str, str]:
        data = self.provider_combo.currentData()
        if not isinstance(data, tuple):
            return "none", "", ""
        kind, server_id = data
        if kind == "auto":
            record = self._record()
            features = len(self._features())
            cv = self.cv_spin.value()
            try:
                info = self._hardware()
                estimate = estimate_training(
                    record.rows if record else 0,
                    features,
                    algorithm=str(self.algorithm_combo.currentData() or ""),
                    cv_folds=cv,
                    available_ram_mb=info.memory.available_mb,
                    cpu_cores=info.cpu_cores,
                )
            except Exception:  # noqa: BLE001
                return "local", "", ""
            recommendation = recommend_provider(
                estimate,
                remote_servers=[server.name for server in self.context.servers()],
                available_ram_mb=info.memory.available_mb,
                platform_mode=self.context.config.platform(),
            )
            if recommendation.provider == "remote":
                server = self.context.config.active_server() or self.context.servers()[0]
                return "remote", server.id, recommendation.reason
            return "local", "", recommendation.reason
        return str(kind), str(server_id), ""

    def _update_readiness(self) -> None:
        try:
            from app.core import shared

            core_ok = shared.shared_core_available()
        except Exception:  # noqa: BLE001
            core_ok = False
        record = self._record()
        features = self._features()
        if record is None:
            self.readiness.message.setText(
                "Import a dataset first. Training readiness appears here."
            )
            self.start_button.setEnabled(False)
            return
        if not features:
            self.readiness.message.setText("Select at least one feature column.")
            self.start_button.setEnabled(False)
            return
        if not self.algorithm_combo.currentData():
            self.readiness.message.setText("Choose an algorithm.")
            self.start_button.setEnabled(False)
            return
        if not core_ok:
            self.readiness.message.setText(
                "The local ML engine is unavailable. Open Diagnostics for the fix, or "
                "choose a remote server."
            )
            self.start_button.setEnabled(
                self.context.remote_allowed() and bool(self.context.servers())
            )
            return
        try:
            info = self._hardware()
            estimate = estimate_training(
                record.rows,
                len(features),
                algorithm=str(self.algorithm_combo.currentData() or ""),
                cv_folds=self.cv_spin.value(),
                available_ram_mb=info.memory.available_mb,
                cpu_cores=info.cpu_cores,
            )
            kind, server_id, reason = self._provider_choice()
            location = (
                "remote server"
                if kind == "remote"
                else "this computer"
                if kind == "local"
                else "no provider"
            )
            lines = [
                f"Estimated memory ~{estimate.estimated_ram_mb / 1024:.1f} GB · "
                f"estimated time {human_duration(estimate.estimated_seconds)} · {location}."
            ]
            if reason:
                lines.append(f"Automatic selection: {reason}")
            lines.extend(estimate.notes)
            if estimate.suggestions:
                lines.append("Suggested fixes: " + " ".join(estimate.suggestions))
            self.readiness.message.setText("\n".join(lines))
            severity = {
                "ready": "success",
                "warning": "warning",
                "blocked": "danger",
            }.get(estimate.level, "info")
            theme = active_theme()
            color = getattr(theme, severity)
            self.readiness.setStyleSheet(
                f"QFrame#subtle {{ border-left: 3px solid {color}; border-radius: 8px; }}"
            )
            self.start_button.setEnabled(kind != "none")
        except Exception as exc:  # noqa: BLE001
            self.readiness.message.setText(f"Could not estimate resources: {exc}")
            self.start_button.setEnabled(True)

    # -- submit --------------------------------------------------------------
    def _start(self, *, config: dict[str, Any] | None = None) -> None:
        project = self.context.active_project
        if project is None:
            return
        record = self._record()
        request = (
            TrainingRequest.from_dict(config)
            if config is not None
            else self._request_from_form(record)
        )
        if request is None:
            return
        request.project_id = project.id
        request.project_name = project.name
        kind, server_id, _reason = self._provider_choice()
        if config is not None:
            kind = str(config.get("provider") or kind)
            server_id = str(config.get("server_id") or server_id)
        if kind == "none":
            QMessageBox.warning(
                self, "No provider", "No local or remote execution provider is enabled."
            )
            return
        request.provider = kind
        request.server_id = server_id
        try:
            provider = self.context.provider(kind, server_id)
            job_id = provider.submit_training(request)
        except (ExecutionError, ProjectError) as exc:
            QMessageBox.warning(self, "Could not start training", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not start training", str(exc))
            return
        self._selected_job_id = job_id
        self._last_log_text = ""
        self._refresh_jobs(select=job_id)
        self.status(f"Training queued as {job_id}")

    def _request_from_form(self, record: DatasetRecord | None) -> TrainingRequest | None:
        project = self.context.active_project
        if record is None or project is None:
            QMessageBox.information(
                self, "No dataset", "Import a dataset before starting training."
            )
            return None
        target = str(self.target_combo.currentData() or "")
        if not target:
            QMessageBox.information(self, "No target", "Choose the column to predict.")
            return None
        features = self._features()
        if not features:
            QMessageBox.information(
                self, "No features", "Select at least one feature column."
            )
            return None
        algorithm = str(self.algorithm_combo.currentData() or "")
        if not algorithm:
            QMessageBox.information(self, "No algorithm", "Choose an algorithm.")
            return None
        name = self.name_edit.text().strip() or f"{algorithm} · {record.name}"
        return TrainingRequest(
            project_id=project.id,
            project_name=project.name,
            dataset_id=record.id,
            dataset_name=record.name,
            dataset_file=str(record.path),
            dataset_rows=record.rows,
            name=name,
            target_column=target,
            feature_columns=features,
            algorithm=algorithm,
            task_type=str(self.task_combo.currentData() or "auto"),
            test_size=self.test_size.value(),
            random_state=self.seed_spin.value(),
            hyperparameters=self._hyperparameters(),
            scale_features=self.scale_check.isChecked(),
            cv_folds=self.cv_spin.value(),
        )

    # -- jobs ----------------------------------------------------------------
    def _refresh_jobs(self, *, select: str = "") -> None:
        if self.context.active_project is None:
            return
        try:
            records = ExperimentStore(self.context.active_project).list()
        except Exception:  # noqa: BLE001
            records = []
        active = [record for record in records if str(record.get("state")) in {
            "queued", "preparing", "downloading", "preprocessing", "training", "evaluating", "saving"
        }]
        finished = [record for record in records if record not in active][:15]
        self._jobs = active + finished
        rows = []
        colors = []
        theme = active_theme()
        for record in self._jobs:
            state = str(record.get("state"))
            rows.append(
                (
                    str(record.get("name") or record.get("id")),
                    str(record.get("provider") or "local"),
                    str(record.get("state_label") or state),
                    f"{float(record.get('progress') or 0):.0f}%",
                )
            )
            colors.append(
                theme.success
                if state == "completed"
                else theme.danger
                if state == "failed"
                else theme.warning
                if state in {"queued", "preparing", "downloading", "preprocessing", "training", "evaluating", "saving"}
                else theme.info
            )
        set_table_rows(self.queue_table, rows, data=[record.get("id") for record in self._jobs])
        set_column_colors(self.queue_table, 2, colors)
        combo_current = select or self._selected_job_id
        self.job_combo.blockSignals(True)
        self.job_combo.clear()
        for record in self._jobs:
            self.job_combo.addItem(
                f"{record.get('name')} · {record.get('state_label')}",
                record.get("id"),
            )
        index = self.job_combo.findData(combo_current)
        if index < 0 and self._jobs:
            index = 0
        if index >= 0:
            self.job_combo.setCurrentIndex(index)
            self._selected_job_id = str(self.job_combo.currentData())
        self.job_combo.blockSignals(False)
        self._render_selected()

    def _job_selected(self) -> None:
        job_id = str(self.job_combo.currentData() or "")
        if job_id == self._selected_job_id:
            return
        self._selected_job_id = job_id
        self._last_log_text = ""
        self._render_selected()

    def _queue_selected(self) -> None:
        job_id = str(selected_row_data(self.queue_table) or "")
        if not job_id:
            return
        index = self.job_combo.findData(job_id)
        if index >= 0:
            self.job_combo.setCurrentIndex(index)

    def _current_job(self) -> dict[str, Any] | None:
        return next(
            (record for record in self._jobs if str(record.get("id")) == self._selected_job_id),
            None,
        )

    def _render_selected(self) -> None:
        record = self._current_job()
        if record is None:
            self.state_label.setText("No job selected")
            self.progress.setValue(0)
            self.message_label.setText(
                "Start a training run to see live progress and logs."
            )
            self.cancel_button.setEnabled(False)
            return
        state = str(record.get("state"))
        self.progress.setValue(int(float(record.get("progress") or 0)))
        self.state_label.setText(
            f"{record.get('state_label') or state} · {record.get('name')}"
        )
        self.message_label.setText(
            str(record.get("message") or "")
            + (
                f"\nError: {record.get('error')}"
                if record.get("error")
                else ""
            )
        )
        self.elapsed_label.setText(self._elapsed(record))
        provider = str(record.get("provider") or "local")
        enabled = state in {
            "queued", "preparing", "downloading", "preprocessing", "training", "evaluating", "saving"
        }
        self.cancel_button.setEnabled(enabled)
        if provider == "remote":
            self.cancel_button.setToolTip(
                "The legacy remote training endpoint cannot be interrupted mid-fit."
            )
        else:
            self.cancel_button.setToolTip(
                "Stops the fit at the next safe stage and keeps a checkpoint when possible."
            )
        metrics = record.get("metrics") or {}
        train_metrics = record.get("train_metrics") or {}
        names = list(dict.fromkeys([*metrics.keys(), *train_metrics.keys()]))
        rows = []
        for name in names:
            rows.append(
                (
                    name,
                    _format_metric(metrics.get(name)),
                    _format_metric(train_metrics.get(name)),
                )
            )
        set_table_rows(self.metrics_table, rows)
        error = str(record.get("error") or "")
        self.error_view.setText(error or "No error.")
        self.error_suggestion.setText(str(record.get("suggested_action") or ""))
        self.error_view.setStyleSheet(
            f"color: {active_theme().danger};" if error else ""
        )
        self._refresh_logs(record)

    def _refresh_logs(self, record: dict[str, Any]) -> None:
        store = ExperimentStore(self.context.active_project)
        try:
            text = store.read_log(record, limit=2000)
        except Exception:  # noqa: BLE001
            text = ""
        path = store.log_path(record)
        self.log_viewer.set_path(path)
        if text != self._last_log_text:
            if text.startswith(self._last_log_text) and self._last_log_text:
                addition = text[len(self._last_log_text):].lstrip("\n")
                if addition:
                    for line in addition.splitlines():
                        self.log_viewer.append_line(line)
            else:
                self.log_viewer.set_lines(text.splitlines())
            self._last_log_text = text

    def _elapsed(self, record: dict[str, Any]) -> str:
        started = str(record.get("started_at") or "")
        if not started:
            return ""
        try:
            start = datetime.fromisoformat(started)
            end = (
                datetime.fromisoformat(str(record["finished_at"]))
                if record.get("finished_at")
                else datetime.now(start.tzinfo)
            )
            seconds = max(0, (end - start).total_seconds())
        except (ValueError, TypeError):
            return ""
        return human_duration(seconds)

    def _poll(self) -> None:
        if not self.isVisible() or self.context.active_project is None:
            return
        self._refresh_jobs()

    # -- actions -------------------------------------------------------------
    def _cancel(self) -> None:
        record = self._current_job()
        if record is None:
            return
        provider_kind = str(record.get("provider") or "local")
        if provider_kind == "remote":
            QMessageBox.information(
                self,
                "Remote cancellation unavailable",
                "The remote server fits the model inside the training request. It cannot "
                "be interrupted from the desktop with this endpoint.\n\n"
                "You can discard the experiment locally; the server may still finish it.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Stop training?",
            "Cancel this job?\n\n"
            "A fit that is already running stops at the next safe point. If the model "
            "has been fitted by then, the artifact is saved before cancellation.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            cancelled = self.context.provider("local").cancel(str(record.get("id")))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Could not cancel", str(exc))
            return
        if not cancelled:
            QMessageBox.information(
                self,
                "Could not cancel",
                "The job already finished or is not running locally.",
            )
        self._refresh_jobs()

    def _retry(self) -> None:
        record = self._current_job()
        if record is None:
            return
        config = dict(record.get("config") or {})
        config["name"] = f"{record.get('name')} (retry)"
        config["provider"] = str(record.get("provider") or "local")
        config["server_id"] = str(record.get("server_id") or "")
        self._start(config=config)

    def _duplicate(self) -> None:
        record = self._current_job()
        if record is None:
            return
        config = dict(record.get("config") or {})
        self._load_config(config)
        self.status("Configuration loaded into the form")

    def _load_config(self, config: dict[str, Any]) -> None:
        dataset_id = str(config.get("dataset_id") or "")
        index = self.dataset_combo.findData(dataset_id)
        if index >= 0:
            self.dataset_combo.setCurrentIndex(index)
        target = str(config.get("target_column") or "")
        index = self.target_combo.findData(target)
        if index >= 0:
            self.target_combo.setCurrentIndex(index)
        features = set(config.get("feature_columns") or [])
        self.feature_list.blockSignals(True)
        for row in range(self.feature_list.count()):
            item = self.feature_list.item(row)
            item.setCheckState(
                Qt.CheckState.Checked if item.text() in features else Qt.CheckState.Unchecked
            )
        self.feature_list.blockSignals(False)
        task_index = self.task_combo.findData(str(config.get("task_type") or "auto"))
        if task_index >= 0:
            self.task_combo.setCurrentIndex(task_index)
        self._populate_algorithms()
        algorithm_index = self.algorithm_combo.findData(str(config.get("algorithm") or ""))
        if algorithm_index >= 0:
            self.algorithm_combo.setCurrentIndex(algorithm_index)
        self.test_size.setValue(float(config.get("test_size") or 0.2))
        self.cv_spin.setValue(int(config.get("cv_folds") or 0))
        self.seed_spin.setValue(int(config.get("random_state") or 42))
        self.scale_check.setChecked(bool(config.get("scale_features", True)))
        self.name_edit.setText(str(config.get("name") or ""))
        provider_item = ("remote", str(config.get("server_id") or "")) if config.get("provider") == "remote" else ("local", "")
        provider_index = self.provider_combo.findData(provider_item)
        if provider_index >= 0:
            self.provider_combo.setCurrentIndex(provider_index)
        if config.get("hyperparameters"):
            self.advanced_group.setChecked(True)
        for name, value in (config.get("hyperparameters") or {}).items():
            entry = self._param_widgets.get(str(name))
            if entry is None:
                continue
            kind, widget = entry
            try:
                if kind == "int":
                    widget.setValue(int(value))  # type: ignore[attr-defined]
                elif kind == "float":
                    widget.setValue(float(value))  # type: ignore[attr-defined]
                elif kind == "bool":
                    widget.setChecked(bool(value))
                elif kind == "select":
                    index = widget.findData(value)  # type: ignore[attr-defined]
                    if index >= 0:
                        widget.setCurrentIndex(index)  # type: ignore[attr-defined]
                else:
                    widget.setText(str(value))  # type: ignore[attr-defined]
            except (TypeError, ValueError):
                continue
        self._update_readiness()

    # -- lifecycle -----------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)


def _format_metric(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"
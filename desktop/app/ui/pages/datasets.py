"""F3 — Dataset manager: import, inspect, profile, split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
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
from app.core.paths import human_size
from app.services.datasets import DatasetError, DatasetRecord, DatasetService
from app.ui.dialogs.dataset_dialogs import ImportDatasetDialog, SplitDialog
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import (
    Card,
    EmptyState,
    InfoBanner,
    KeyValueRow,
    PageHeader,
    make_table,
    selected_row_data,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


class DatasetsPage(BasePage):
    def _build(self) -> None:
        self._records: list[DatasetRecord] = []
        self._selected: DatasetRecord | None = None
        self._preview_generation = 0
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Datasets", "Import tabular data, inspect its profile and create splits."
        )
        header_layout.addWidget(self.page_header, 1)
        self.import_button = QPushButton("Import dataset")
        self.import_button.setObjectName("primary")
        self.import_button.clicked.connect(self._import)
        header_layout.addWidget(self.import_button)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        header_layout.addWidget(refresh)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Datasets belong to a project. Open or create one from the Projects page.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        self.banner = InfoBanner(
            "Dataset note", "", severity="info", action=""
        )
        self.banner.setVisible(False)
        layout.addWidget(self.banner)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.table = make_table(["Dataset", "Rows", "Columns"])
        self.table.itemSelectionChanged.connect(self._selection_changed)
        left_layout.addWidget(self.table)
        self.empty = EmptyState(
            "No datasets yet",
            "Import a CSV, JSON, JSONL or Parquet file into this project.",
            action="Import dataset",
        )
        self.empty.button.clicked.connect(self._import)
        left_layout.addWidget(self.empty)
        self.splitter.addWidget(left)

        detail = Card()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(18, 16, 18, 16)
        detail_layout.setSpacing(10)
        title_row = QHBoxLayout()
        self.detail_title = QLabel("Select a dataset")
        self.detail_title.setObjectName("sectionTitle")
        self.detail_title.setWordWrap(True)
        title_row.addWidget(self.detail_title, 1)
        self.target_combo = QComboBox()
        self.target_combo.setMinimumWidth(150)
        self.target_combo.setToolTip("Column the model should predict")
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        self.target_label = QLabel("Target")
        self.target_label.setObjectName("muted")
        title_row.addWidget(self.target_label)
        title_row.addWidget(self.target_combo)
        detail_layout.addLayout(title_row)

        self.tabs = QTabWidget()
        overview = QWidget()
        overview_layout = QVBoxLayout(overview)
        overview_layout.setContentsMargins(10, 10, 10, 10)
        overview_layout.setSpacing(5)
        self.summary_rows: dict[str, KeyValueRow] = {}
        for key, label in (
            ("path", "File"),
            ("rows", "Rows"),
            ("columns", "Columns"),
            ("missing", "Missing cells"),
            ("duplicates", "Duplicate rows"),
            ("memory", "Memory"),
            ("sha", "SHA-256"),
        ):
            row = KeyValueRow(label)
            self.summary_rows[key] = row
            overview_layout.addWidget(row)
        distribution_label = QLabel("Class distribution")
        distribution_label.setObjectName("sectionTitle")
        overview_layout.addWidget(distribution_label)
        self.distribution = make_table(["Value", "Count", "Percent"], sortable=False)
        self.distribution.setMinimumHeight(130)
        overview_layout.addWidget(self.distribution)
        splits_label = QLabel("Splits")
        splits_label.setObjectName("sectionTitle")
        overview_layout.addWidget(splits_label)
        self.splits = make_table(["Split", "File", "Rows", "Seed"], sortable=False)
        self.splits.setMinimumHeight(90)
        overview_layout.addWidget(self.splits)
        overview_layout.addStretch(1)
        self.tabs.addTab(overview, "Overview")

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(10, 10, 10, 10)
        self.preview_hint = QLabel("Select a dataset to preview its first rows.")
        self.preview_hint.setObjectName("muted")
        preview_layout.addWidget(self.preview_hint)
        self.preview_table = QTableWidget()
        self.preview_table.verticalHeader().setVisible(False)
        preview_layout.addWidget(self.preview_table, 1)
        self.tabs.addTab(preview, "Preview")

        columns_page = QWidget()
        columns_layout = QVBoxLayout(columns_page)
        columns_layout.setContentsMargins(10, 10, 10, 10)
        self.columns_table = make_table(
            ["Column", "Kind", "Dtype", "Missing", "Unique", "Suggested task"]
        )
        columns_layout.addWidget(self.columns_table)
        self.tabs.addTab(columns_page, "Columns")
        detail_layout.addWidget(self.tabs, 1)

        actions = QHBoxLayout()
        self.split_button = QPushButton("Create splits")
        self.split_button.clicked.connect(self._split)
        actions.addWidget(self.split_button)
        self.profile_button = QPushButton("Re-profile")
        self.profile_button.clicked.connect(self._reprofile)
        actions.addWidget(self.profile_button)
        self.folder_button = QPushButton("Open folder")
        self.folder_button.clicked.connect(self._open_folder)
        actions.addWidget(self.folder_button)
        actions.addStretch(1)
        self.delete_button = QPushButton("Delete dataset")
        self.delete_button.setObjectName("danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.delete_button)
        detail_layout.addLayout(actions)
        self._set_detail_enabled(False)
        self.splitter.addWidget(detail)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setSizes([320, 820])
        layout.addWidget(self.splitter, 1)
        self.no_project.button.clicked.connect(
            lambda: self.window().navigate("projects")
            if hasattr(self.window(), "navigate")
            else None
        )

    # -- data ---------------------------------------------------------------
    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.splitter.setVisible(project is not None)
        self.import_button.setEnabled(project is not None)
        if project is None:
            return
        try:
            self._records = DatasetService(project).list()
        except Exception as exc:  # noqa: BLE001
            self._records = []
            self._show_banner(str(exc), "danger")
        current_id = self._selected.id if self._selected else ""
        rows = []
        for record in self._records:
            rows.append(
                (
                    record.name,
                    f"{record.rows:,}" if record.profiled else "—",
                    str(len(record.columns)) if record.profiled else "—",
                )
            )
        set_table_rows(self.table, rows, data=[record.id for record in self._records])
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if not rows:
            self._selected = None
            self._set_detail_enabled(False)
            self.detail_title.setText("Select a dataset")
            return
        target_row = 0
        if current_id:
            for index, record in enumerate(self._records):
                if record.id == current_id:
                    target_row = index
                    break
        self.table.blockSignals(True)
        self.table.selectRow(target_row)
        self.table.blockSignals(False)
        self._selection_changed()

    def _selected_record(self) -> DatasetRecord | None:
        dataset_id = selected_row_data(self.table)
        return next((record for record in self._records if record.id == dataset_id), None)

    def _selection_changed(self) -> None:
        record = self._selected_record()
        self._selected = record
        self._set_detail_enabled(record is not None)
        if record is None:
            return
        self.detail_title.setText(record.name)
        self.summary_rows["path"].set_value(str(record.path))
        profile = record.profile or {}
        self.summary_rows["rows"].set_value(f"{record.rows:,}")
        self.summary_rows["columns"].set_value(str(len(record.columns)))
        missing = sum(int(column.get("missing") or 0) for column in record.columns)
        self.summary_rows["missing"].set_value(f"{missing:,}")
        self.summary_rows["duplicates"].set_value(
            f"{int(profile.get('duplicate_rows') or 0):,}"
        )
        memory = profile.get("memory_bytes")
        self.summary_rows["memory"].set_value(human_size(memory) if memory else "—")
        self.summary_rows["sha"].set_value((record.sha256 or "—")[:24] + "…" if record.sha256 else "—")
        if record.profile_error:
            self._show_banner(record.profile_error, "warning")
        elif not record.profiled:
            self._show_banner(
                "This dataset has not been profiled. Use Re-profile to inspect it.",
                "info",
            )
        else:
            self.banner.setVisible(False)
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItem("No target", "")
        for column in record.columns:
            self.target_combo.addItem(str(column.get("name")), str(column.get("name")))
        if record.target:
            index = self.target_combo.findData(record.target)
            if index >= 0:
                self.target_combo.setCurrentIndex(index)
        self.target_combo.blockSignals(False)
        distribution = profile.get("class_distribution") or []
        set_table_rows(
            self.distribution,
            [
                (item["value"], f"{item['count']:,}", f"{item['percent']:.1f}%")
                for item in distribution
            ],
        )
        set_table_rows(
            self.splits,
            [
                (item.get("name", ""), item.get("file", ""), f"{item.get('rows', 0):,}", str(item.get("seed", "")))
                for item in (record.splits or [])
            ],
        )
        set_table_rows(
            self.columns_table,
            [
                (
                    column.get("name", ""),
                    column.get("kind", ""),
                    column.get("dtype", ""),
                    f"{int(column.get('missing') or 0):,}",
                    f"{int(column.get('unique') or 0):,}",
                    column.get("suggested_task") or "—",
                )
                for column in record.columns
            ],
        )
        self._load_preview(record)

    def _load_preview(self, record: DatasetRecord) -> None:
        self._preview_generation += 1
        generation = self._preview_generation
        self.preview_hint.setText("Loading preview…")
        service = DatasetService(self.context.active_project)
        worker = FunctionWorker(lambda: service.preview(record, 20))
        self.table.setEnabled(False)

        def done(result: Any) -> None:
            self.table.setEnabled(True)
            if generation != self._preview_generation:
                return
            data = result if isinstance(result, dict) else {}
            headers = data.get("headers") or []
            rows = data.get("rows") or []
            self.preview_table.clear()
            self.preview_table.setColumnCount(len(headers))
            self.preview_table.setHorizontalHeaderLabels(headers)
            self.preview_table.setRowCount(len(rows))
            for row_index, row in enumerate(rows):
                for column_index, value in enumerate(row):
                    from PyQt6.QtWidgets import QTableWidgetItem

                    item = QTableWidgetItem("" if value is None else str(value))
                    self.preview_table.setItem(row_index, column_index, item)
            self.preview_table.resizeColumnsToContents()
            self.preview_hint.setText(f"First {len(rows)} rows · {len(headers)} columns")
            self.preview_table.setVisible(bool(headers))

        def failed(message: str, details: str) -> None:
            del details
            self.table.setEnabled(True)
            if generation == self._preview_generation:
                self.preview_hint.setText(message)

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _set_detail_enabled(self, enabled: bool) -> None:
        for widget in (
            self.tabs,
            self.target_combo,
            self.target_label,
            self.split_button,
            self.profile_button,
            self.folder_button,
            self.delete_button,
        ):
            widget.setEnabled(enabled)

    def _show_banner(self, text: str, severity: str) -> None:
        self.banner.message.setText(text)
        self.banner.setVisible(True)
        theme = {
            "danger": "#ff6b81",
            "warning": "#f3b95f",
            "info": "#6fb4ff",
            "success": "#3ddc97",
        }.get(severity, "#6fb4ff")
        self.banner.setStyleSheet(
            f"QFrame#subtle {{ border-left: 3px solid {theme}; border-radius: 8px; }}"
        )

    # -- actions -------------------------------------------------------------
    def _import(self) -> None:
        project = self.context.active_project
        if project is None:
            self.window().navigate("projects")
            return
        dialog = ImportDatasetDialog(
            self, initial_dir=self.context.config.dataset_root_path()
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        self.import_button.setEnabled(False)
        self.import_button.setText("Importing…")
        service = DatasetService(project)
        worker = FunctionWorker(
            service.import_file,
            values["path"],
            name=values["name"],
            profile=values["profile"],
        )
        worker.progressed.connect(self._import_progress)
        worker.succeeded.connect(self._import_done)
        worker.failed.connect(self._import_failed)
        start_worker(self, worker)

    def _import_progress(self, message: str) -> None:
        self.page_header.set_subtitle(message)

    def _import_done(self, record: object) -> None:
        self.import_button.setEnabled(True)
        self.import_button.setText("Import dataset")
        self.page_header.set_subtitle(
            "Import tabular data, inspect its profile and create splits."
        )
        self.refresh()
        if isinstance(record, DatasetRecord):
            for index, candidate in enumerate(self._records):
                if candidate.id == record.id:
                    self.table.selectRow(index)
                    break
            self.status(f"Imported {record.name} ({record.size_label})")

    def _import_failed(self, message: str, details: str) -> None:
        del details
        self.import_button.setEnabled(True)
        self.import_button.setText("Import dataset")
        self.page_header.set_subtitle(
            "Import tabular data, inspect its profile and create splits."
        )
        QMessageBox.warning(self, "Import failed", message)

    def _target_changed(self, _index: int) -> None:
        record = self._selected
        project = self.context.active_project
        if record is None or project is None:
            return
        target = str(self.target_combo.currentData() or "")
        if target == record.target:
            return
        try:
            DatasetService(project).set_target(record, target)
        except DatasetError as exc:
            QMessageBox.warning(self, "Could not set target", str(exc))
            return
        self.refresh()

    def _reprofile(self) -> None:
        record = self._selected
        project = self.context.active_project
        if record is None or project is None:
            return
        self.profile_button.setEnabled(False)
        self.profile_button.setText("Profiling…")
        service = DatasetService(project)

        def done(_result: object) -> None:
            self.profile_button.setEnabled(True)
            self.profile_button.setText("Re-profile")
            self.refresh()

        def failed(message: str, _details: str) -> None:
            self.profile_button.setEnabled(True)
            self.profile_button.setText("Re-profile")
            QMessageBox.warning(self, "Profiling failed", message)

        worker = FunctionWorker(service.profile, record)
        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _split(self) -> None:
        record = self._selected
        project = self.context.active_project
        if record is None or project is None:
            return
        dialog = SplitDialog(record, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        self.split_button.setEnabled(False)
        service = DatasetService(project)
        worker = FunctionWorker(service.split, record, **values)

        def done(manifest: object) -> None:
            self.split_button.setEnabled(True)
            self.refresh()
            count = len(manifest) if isinstance(manifest, list) else 0
            self.status(f"Created {count} split file(s)")

        def failed(message: str, _details: str) -> None:
            self.split_button.setEnabled(True)
            QMessageBox.warning(self, "Could not create splits", message)

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        start_worker(self, worker)

    def _open_folder(self) -> None:
        if self._selected is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._selected.directory))

    def _delete(self) -> None:
        record = self._selected
        project = self.context.active_project
        if record is None or project is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete dataset?",
            f"Delete '{record.name}' and its copies/splits?\n\n"
            "The original file you imported is not touched, but the project copy is "
            "removed permanently.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            DatasetService(project).delete(record, confirmed=True)
        except DatasetError as exc:
            QMessageBox.warning(self, "Could not delete dataset", str(exc))
            return
        self._selected = None
        self.refresh()
        self.status("Dataset deleted")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
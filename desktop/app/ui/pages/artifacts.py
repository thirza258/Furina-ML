"""F14 — Artifact manager."""

from __future__ import annotations


from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QWidget,
)

from app.context import AppContext
from app.core.paths import human_size
from app.services.artifacts import ArtifactError, ArtifactService, CATEGORY_DIRS
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import (
    EmptyState,
    PageHeader,
    make_table,
    selected_row_data,
    set_table_rows,
)
from app.workers.base import FunctionWorker, start_worker


class ArtifactsPage(BasePage):
    def _build(self) -> None:
        self._entries = []
        self._visible = []
        self._workers: list[FunctionWorker] = []

        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Artifacts", "Models, checkpoints, reports, predictions and logs."
        )
        header_layout.addWidget(self.page_header, 1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        header_layout.addWidget(self.refresh_button)
        layout.addWidget(header)

        self.no_project = EmptyState(
            "No project is open",
            "Artifacts are scoped to the active project. Open a project to browse them.",
            action="Go to projects",
        )
        layout.addWidget(self.no_project)

        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.category = QComboBox()
        self.category.addItem("All categories", "")
        for _folder, label in CATEGORY_DIRS:
            self.category.addItem(label, label)
        self.category.currentIndexChanged.connect(self._apply_filter)
        filters.addWidget(self.category)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by file name…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        filters.addWidget(self.search, 1)
        layout.addLayout(filters)

        self.table = make_table(["Category", "File", "Size", "Modified", "Path"])
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda _index: self._open())
        layout.addWidget(self.table, 1)
        self.empty = EmptyState(
            "No artifacts yet",
            "Training produces model files, reports and logs here.",
        )
        layout.addWidget(self.empty)

        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self._open)
        actions.addWidget(self.open_button)
        self.reveal_button = QPushButton("Show in folder")
        self.reveal_button.clicked.connect(self._reveal)
        actions.addWidget(self.reveal_button)
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self._export)
        actions.addWidget(self.export_button)
        self.zip_button = QPushButton("Compress")
        self.zip_button.clicked.connect(self._compress)
        actions.addWidget(self.zip_button)
        actions.addStretch(1)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)
        self._set_actions(False)
        self.no_project.button.clicked.connect(
            lambda: self.window().navigate("projects")
            if hasattr(self.window(), "navigate")
            else None
        )

    def refresh(self) -> None:
        project = self.context.active_project
        self.no_project.setVisible(project is None)
        self.table.setVisible(project is not None)
        self.refresh_button.setEnabled(project is not None)
        if project is None:
            self._entries = []
            self._apply_filter()
            return
        service = ArtifactService(project)
        self.refresh_button.setEnabled(False)
        worker = FunctionWorker(service.scan)
        worker.succeeded.connect(self._scan_done)
        worker.failed.connect(self._scan_failed)
        start_worker(self, worker)

    def _scan_done(self, entries: object) -> None:
        self.refresh_button.setEnabled(True)
        self._entries = list(entries or []) if isinstance(entries, list) else []
        self._apply_filter()

    def _scan_failed(self, message: str, _details: str) -> None:
        self.refresh_button.setEnabled(True)
        QMessageBox.warning(self, "Could not scan artifacts", message)

    def _apply_filter(self) -> None:
        category = str(self.category.currentData() or "")
        needle = self.search.text().strip().lower()
        self._visible = [
            entry
            for entry in self._entries
            if (not category or entry.category == category)
            and (not needle or needle in entry.name.lower())
        ]
        set_table_rows(
            self.table,
            [
                (
                    entry.category,
                    entry.name,
                    entry.size_label,
                    entry.modified_label,
                    str(entry.path),
                )
                for entry in self._visible
            ],
            data=[str(entry.path) for entry in self._visible],
        )
        self.empty.setVisible(not self._visible)
        self.table.setVisible(bool(self._visible))
        total = sum(entry.size_bytes for entry in self._entries)
        self.summary.setText(
            f"{len(self._visible)} of {len(self._entries)} file(s) shown · "
            f"{human_size(total)} on disk"
        )
        self._selection_changed()

    def _selected_entry(self):
        path = selected_row_data(self.table)
        return next(
            (entry for entry in self._visible if str(entry.path) == path), None
        )

    def _selection_changed(self) -> None:
        self._set_actions(self._selected_entry() is not None)

    def _set_actions(self, enabled: bool) -> None:
        for button in (
            self.open_button,
            self.reveal_button,
            self.export_button,
            self.zip_button,
            self.delete_button,
        ):
            button.setEnabled(enabled)

    # -- actions -------------------------------------------------------------
    def _open(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(entry.path)))

    def _reveal(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(entry.path.parent)))

    def _export(self) -> None:
        entry = self._selected_entry()
        project = self.context.active_project
        if entry is None or project is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export artifact", entry.name, "All files (*)"
        )
        if not path:
            return
        try:
            ArtifactService(project).export(entry.path, path)
            self.status(f"Exported to {path}")
        except (ArtifactError, OSError) as exc:
            QMessageBox.warning(self, "Could not export", str(exc))

    def _compress(self) -> None:
        entry = self._selected_entry()
        project = self.context.active_project
        if entry is None or project is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save compressed artifact",
            str(entry.path.with_suffix(entry.path.suffix + ".zip")),
            "Zip archives (*.zip)",
        )
        if not path:
            return
        try:
            target = ArtifactService(project).compress(entry.path, path)
            self.status(f"Compressed to {target}")
        except (ArtifactError, OSError) as exc:
            QMessageBox.warning(self, "Could not compress", str(exc))

    def _delete(self) -> None:
        entry = self._selected_entry()
        project = self.context.active_project
        if entry is None or project is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete artifact?",
            f"Delete '{entry.name}'?\n\nThis cannot be undone. Datasets and project "
            "manifests are protected and never appear in this list.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            ArtifactService(project).delete(entry.path, confirmed=True)
        except (ArtifactError, OSError) as exc:
            QMessageBox.warning(self, "Could not delete", str(exc))
            return
        self.refresh()
        self.status("Artifact deleted")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()
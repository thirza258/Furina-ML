"""F2 — Project management."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtCore import QUrl
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.services.datasets import DatasetError, DatasetService
from app.services.experiments import ExperimentStore
from app.services.models import ModelService
from app.services.projects import Project, ProjectError
from app.ui.dialogs.project_dialogs import ProjectDialog, create_project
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


class ProjectsPage(BasePage):
    project_opened = pyqtSignal(str)

    def _build(self) -> None:
        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Projects", "Workspaces for datasets, experiments and models."
        )
        header_layout.addWidget(self.page_header, 1)
        self.new_button = QPushButton("New project")
        self.new_button.setObjectName("primary")
        self.new_button.clicked.connect(self._create)
        header_layout.addWidget(self.new_button)
        layout.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        self.table = make_table(["Project", "Type", "Updated", "Backend"])
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda _index: self.open_selected())
        left_layout.addWidget(self.table, 1)
        self.empty = EmptyState(
            "No projects yet",
            "Create a project to keep data, experiments and artifacts in one place.",
            action="Create project",
        )
        self.empty.button.clicked.connect(self._create)
        left_layout.addWidget(self.empty)
        splitter.addWidget(left)

        detail = Card()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(18, 16, 18, 16)
        detail_layout.setSpacing(9)
        self.detail_title = QLabel("Select a project")
        self.detail_title.setObjectName("sectionTitle")
        self.detail_title.setWordWrap(True)
        detail_layout.addWidget(self.detail_title)
        self.detail_description = QLabel("")
        self.detail_description.setObjectName("muted")
        self.detail_description.setWordWrap(True)
        detail_layout.addWidget(self.detail_description)
        self.info_rows: dict[str, KeyValueRow] = {}
        for key, label in (
            ("path", "Directory"),
            ("datasets", "Datasets"),
            ("experiments", "Experiments"),
            ("models", "Models"),
            ("backend", "Training backend"),
        ):
            row = KeyValueRow(label)
            self.info_rows[key] = row
            detail_layout.addWidget(row)
        detail_layout.addStretch(1)
        self.open_button = QPushButton("Open project")
        self.open_button.setObjectName("primary")
        self.open_button.clicked.connect(self.open_selected)
        self.open_button.setEnabled(False)
        detail_layout.addWidget(self.open_button)
        edit_button = QPushButton("Edit details")
        edit_button.clicked.connect(self._edit)
        edit_button.setEnabled(False)
        self.edit_button = edit_button
        detail_layout.addWidget(edit_button)
        folder_button = QPushButton("Open folder")
        folder_button.clicked.connect(self._open_folder)
        folder_button.setEnabled(False)
        self.folder_button = folder_button
        detail_layout.addWidget(folder_button)
        delete_button = QPushButton("Move to trash")
        delete_button.setObjectName("danger")
        delete_button.clicked.connect(self._delete)
        delete_button.setEnabled(False)
        self.delete_button = delete_button
        detail_layout.addWidget(delete_button)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)
        self._projects: list[Project] = []

    def refresh(self) -> None:
        self._projects = self.context.projects.list()
        rows = [
            (
                project.name,
                project.type_label,
                project.updated_at[:16].replace("T", " "),
                project.training_backend,
            )
            for project in self._projects
        ]
        set_table_rows(
            self.table,
            rows,
            data=[project.id for project in self._projects],
        )
        self.empty.setVisible(not rows)
        self.table.setVisible(bool(rows))
        if self._projects and self.table.currentRow() < 0:
            self.table.selectRow(0)
        self._selection_changed()

    def _selected_project(self) -> Project | None:
        project_id = selected_row_data(self.table)
        return next(
            (project for project in self._projects if project.id == project_id), None
        )

    def _selection_changed(self) -> None:
        project = self._selected_project()
        enabled = project is not None
        for button in (self.open_button, self.edit_button, self.folder_button, self.delete_button):
            button.setEnabled(enabled)
        if project is None:
            self.detail_title.setText("Select a project")
            self.detail_description.setText("")
            for row in self.info_rows.values():
                row.set_value("")
            return
        self.detail_title.setText(project.name)
        self.detail_description.setText(project.description or "No description.")
        self.info_rows["path"].set_value(project.directory)
        self.info_rows["backend"].set_value(project.training_backend)
        try:
            datasets = len(DatasetService(project).list())
            experiments = len(ExperimentStore(project).list())
            models = len(ModelService(project).list())
            self.info_rows["datasets"].set_value(str(datasets))
            self.info_rows["experiments"].set_value(str(experiments))
            self.info_rows["models"].set_value(str(models))
        except Exception:  # noqa: BLE001 - counts are informative only
            for key in ("datasets", "experiments", "models"):
                self.info_rows[key].set_value("—")

    def _create(self) -> None:
        project = create_project(self.context.projects, self)
        if project is not None:
            self.context.set_active_project(project)
            self.refresh()
            self.project_opened.emit(project.id)
            self.status(f"Created project {project.name}")

    def _edit(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        dialog = ProjectDialog(project, self)
        if dialog.exec() != ProjectDialog.DialogCode.Accepted:
            return
        try:
            dialog.apply_to(project)
            self.context.projects.save(project)
            if self.context.active_project and self.context.active_project.id == project.id:
                self.context.active_project = project
            self.refresh()
        except ProjectError as exc:
            QMessageBox.warning(self, "Could not save project", str(exc))

    def open_selected(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        try:
            project = self.context.select_project(project.id)
        except ProjectError as exc:
            QMessageBox.warning(self, "Could not open project", str(exc))
            return
        self.status(f"Opened {project.name}")
        self.project_opened.emit(project.id)

    def _open_folder(self) -> None:
        project = self._selected_project()
        if project is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(project.root)))

    def _delete(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        message = QMessageBox(self)
        message.setWindowTitle("Move project to trash?")
        message.setIcon(QMessageBox.Icon.Warning)
        message.setText(
            f"Move '{project.name}' to the workspace trash?\n\n"
            "Datasets, experiments and model artifacts stay recoverable in the trash "
            "folder, but the project disappears from Furina-ML."
        )
        message.setStandardButtons(
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes
        )
        message.button(QMessageBox.StandardButton.Yes).setText("Move to trash")
        if message.exec() != QMessageBox.StandardButton.Yes:
            return
        try:
            self.context.projects.delete(project, confirmed=True)
        except ProjectError as exc:
            QMessageBox.warning(self, "Could not delete project", str(exc))
            return
        if self.context.active_project and self.context.active_project.id == project.id:
            self.context.set_active_project(None)
        self.refresh()
        self.status("Project moved to trash")
"""Project creation and editing dialogs."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.services.projects import PROJECT_TYPES, Project, ProjectError


class ProjectDialog(QDialog):
    def __init__(
        self,
        project: Project | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("New project" if project is None else "Edit project")
        self.setMinimumWidth(480)
        self._project = project
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        intro = QLabel(
            "A project keeps its datasets, experiments, models and artifacts together "
            "inside the workspace."
        )
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        layout.addWidget(intro)
        form = QFormLayout()
        form.setSpacing(8)
        self.name = QLineEdit(project.name if project else "")
        self.name.setPlaceholderText("My tabular experiment")
        form.addRow("Name", self.name)
        self.description = QPlainTextEdit(project.description if project else "")
        self.description.setPlaceholderText("What will this project explore?")
        self.description.setFixedHeight(70)
        form.addRow("Description", self.description)
        self.project_type = QComboBox()
        for value, label in PROJECT_TYPES:
            self.project_type.addItem(label, value)
        if project:
            index = self.project_type.findData(project.project_type)
            if index >= 0:
                self.project_type.setCurrentIndex(index)
        form.addRow("Project type", self.project_type)
        self.backend = QComboBox()
        self.backend.addItem("scikit-learn (built-in tabular engine)", "scikit-learn")
        self.backend.setEnabled(False)
        self.backend.setToolTip(
            "The desktop reuses the Furina ML scikit-learn engine. Other backends run "
            "on a remote Furina-ML deployment."
        )
        form.addRow("Training backend", self.backend)
        layout.addLayout(form)
        self.error = QLabel()
        self.error.setStyleSheet("color: #ff6b81;")
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self._save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self._save_button.setText("Create project" if project is None else "Save")
        self._save_button.setObjectName("primary")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        if not self.name.text().strip():
            self.error.setText("Give the project a name.")
            self.error.setVisible(True)
            return
        self.accept()

    def values(self) -> dict[str, str]:
        return {
            "name": self.name.text().strip(),
            "description": self.description.toPlainText().strip(),
            "project_type": str(self.project_type.currentData()),
            "training_backend": str(self.backend.currentData()),
        }

    def apply_to(self, project: Project) -> Project:
        values = self.values()
        project.name = values["name"]
        project.description = values["description"]
        project.project_type = values["project_type"]
        return project


def create_project(store, parent: QWidget | None = None) -> Project | None:
    dialog = ProjectDialog(parent=parent)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    values = dialog.values()
    try:
        return store.create(
            values["name"],
            description=values["description"],
            project_type=values["project_type"],
            training_backend=values["training_backend"],
        )
    except ProjectError as exc:
        from PyQt6.QtWidgets import QMessageBox

        QMessageBox.warning(parent, "Could not create project", str(exc))
        return None
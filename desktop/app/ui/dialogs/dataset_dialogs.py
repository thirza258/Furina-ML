"""Dataset import and split dialogs."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.services.datasets import TABULAR_SUFFIXES, DatasetRecord


class ImportDatasetDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_dir: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._initial_dir = Path(initial_dir) if initial_dir else Path.home()
        self.setWindowTitle("Import dataset")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        note = QLabel(
            "CSV, TSV, JSON, JSONL, Parquet and newline-delimited text are supported by "
            "the built-in tabular engine. The file is copied into the active project."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        form = QFormLayout()
        form.setSpacing(8)
        file_row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setPlaceholderText("Choose a dataset file…")
        file_row.addWidget(self.path, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        file_row.addWidget(browse)
        form.addRow("File", file_row)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Defaults to the file name")
        form.addRow("Dataset name", self.name)
        self.profile = QCheckBox("Profile columns after import")
        self.profile.setChecked(True)
        form.addRow("", self.profile)
        layout.addLayout(form)
        self.error = QLabel()
        self.error.setStyleSheet("color: #ff6b81;")
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Open).setText("Import")
        buttons.button(QDialogButtonBox.StandardButton.Open).setObjectName("primary")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(TABULAR_SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a dataset",
            str(self._initial_dir),
            f"Tabular datasets ({patterns});;All files (*)",
        )
        if path:
            self.path.setText(path)
            if not self.name.text().strip():
                self.name.setText(Path(path).stem)

    def _accept(self) -> None:
        path = Path(self.path.text().strip()).expanduser()
        if not path.is_file():
            self.error.setText("Choose an existing dataset file.")
            self.error.setVisible(True)
            return
        if path.suffix.lower() not in TABULAR_SUFFIXES:
            self.error.setText(
                "That file type is not supported. Use CSV, TSV, JSON, JSONL, Parquet or .txt."
            )
            self.error.setVisible(True)
            return
        self.accept()

    def values(self) -> dict[str, object]:
        return {
            "path": Path(self.path.text().strip()).expanduser(),
            "name": self.name.text().strip(),
            "profile": self.profile.isChecked(),
        }


class SplitDialog(QDialog):
    def __init__(self, record: DatasetRecord, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Create splits · {record.name}")
        self.setMinimumWidth(420)
        self._record = record
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        note = QLabel(
            "Splits are written as CSV files next to the dataset. The source file is "
            "never modified."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        form.setSpacing(8)
        self.train = QDoubleSpinBox()
        self.train.setRange(0.1, 0.95)
        self.train.setSingleStep(0.05)
        self.train.setDecimals(2)
        self.train.setValue(0.7)
        form.addRow("Train fraction", self.train)
        self.validation = QDoubleSpinBox()
        self.validation.setRange(0.0, 0.45)
        self.validation.setSingleStep(0.05)
        self.validation.setDecimals(2)
        self.validation.setValue(0.15)
        form.addRow("Validation fraction", self.validation)
        self.test = QDoubleSpinBox()
        self.test.setRange(0.0, 0.45)
        self.test.setSingleStep(0.05)
        self.test.setDecimals(2)
        self.test.setValue(0.15)
        form.addRow("Test fraction", self.test)
        self.target = QComboBox()
        self.target.addItem("No target selection", "")
        for column in record.columns:
            self.target.addItem(str(column.get("name")), str(column.get("name")))
        if record.target:
            index = self.target.findData(record.target)
            if index >= 0:
                self.target.setCurrentIndex(index)
        form.addRow("Target column", self.target)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(42)
        form.addRow("Random seed", self.seed)
        self.stratify = QCheckBox("Stratify by target when possible")
        self.stratify.setChecked(True)
        form.addRow("", self.stratify)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Create splits")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, object]:
        return {
            "train": self.train.value(),
            "validation": self.validation.value(),
            "test": self.test.value(),
            "target": str(self.target.currentData()),
            "seed": self.seed.value(),
            "stratify": self.stratify.isChecked(),
        }
"""F25 — Academy: course notebooks bundled with the repository."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.jsonutil import read_json, write_json
from app.core.paths import bundled_root, ensure_dir
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import InfoBanner, PageHeader

COURSES = (
    ("math-foundations", "Math Foundations"),
    ("neural-networks", "Neural Networks"),
    ("base-models", "Base Models"),
    ("intermediate-models", "Intermediate Models"),
    ("transformers", "Transformers"),
    ("llms", "LLMs"),
    ("vision-language", "Vision-Language"),
    ("voice", "Voice"),
    ("workbench", "Furina Workbench"),
    ("autograd", "Autograd"),
    ("cuda-base-models", "CUDA Base Models"),
    ("tools", "Tools"),
)


def notebooks_root() -> Path | None:
    frozen = bundled_root()
    candidates = []
    if frozen is not None:
        candidates.extend([frozen / "notebooks", Path(__file__).resolve().parents[4] / "notebooks"])
    candidates.append(Path(__file__).resolve().parents[4] / "notebooks")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


class AcademyPage(BasePage):
    def _build(self) -> None:
        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Academy",
            "Course notebooks from the Furina-ML learning path. Progress is tracked locally.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.jupyter_button = QPushButton("Launch local Jupyter")
        self.jupyter_button.clicked.connect(self._launch_jupyter)
        header_layout.addWidget(self.jupyter_button)
        self.folder_button = QPushButton("Open notebooks folder")
        self.folder_button.clicked.connect(self._open_folder)
        header_layout.addWidget(self.folder_button)
        layout.addWidget(header)

        self.banner = InfoBanner(
            "Notebooks are optional",
            "The native desktop workflow does not depend on Jupyter. Use a notebook when "
            "the course or a deep-learning experiment needs it.",
            severity="info",
        )
        layout.addWidget(self.banner)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Course / lesson", "Notebook"])
        self.tree.setAlternatingRowColors(True)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemDoubleClicked.connect(self._open_item)
        layout.addWidget(self.tree, 1)
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("muted")
        layout.addWidget(self.progress_label)
        self._root = notebooks_root()
        self._progress_path = ensure_dir(self.context.config.workspace_path / "academy") / "progress.json"
        self._progress: dict[str, bool] = {
            str(key): bool(value)
            for key, value in (read_json(self._progress_path, {}) or {}).items()
        }
        self._loading = False
        self._populate()

    def refresh(self) -> None:
        self._progress = {
            str(key): bool(value)
            for key, value in (read_json(self._progress_path, {}) or {}).items()
        }
        self._populate()

    def _populate(self) -> None:
        self._loading = True
        self.tree.clear()
        if self._root is None:
            self.banner.message.setText(
                "The bundled notebooks folder was not found in this installation. "
                "Open the repository's notebooks/ directory or use a source checkout."
            )
            self.jupyter_button.setEnabled(False)
            self.folder_button.setEnabled(False)
            self._loading = False
            return
        total = 0
        done = 0
        for folder, title in COURSES:
            directory = self._root / folder
            notebooks = sorted(directory.glob("*.ipynb")) if directory.is_dir() else []
            if not notebooks:
                continue
            course_item = QTreeWidgetItem([title, f"{len(notebooks)} notebooks"])
            course_item.setFlags(
                course_item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
            )
            self.tree.addTopLevelItem(course_item)
            course_item.setExpanded(True)
            for notebook in notebooks:
                key = f"{folder}/{notebook.name}"
                item = QTreeWidgetItem([notebook.stem.replace("_", " ").title(), notebook.name])
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked if self._progress.get(key) else Qt.CheckState.Unchecked,
                )
                item.setData(0, Qt.ItemDataRole.UserRole, str(notebook))
                course_item.addChild(item)
                total += 1
                done += 1 if self._progress.get(key) else 0
        for index in range(self.tree.columnCount()):
            self.tree.resizeColumnToContents(index)
        self.progress_label.setText(
            f"{done} of {total} notebook(s) marked complete"
            if total
            else "No notebooks were found in the bundled folders."
        )
        self._loading = False

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._loading or column != 0:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if not path:
            return
        relative = Path(str(path)).relative_to(self._root).as_posix() if self._root else str(path)
        self._progress[relative] = item.checkState(0) == Qt.CheckState.Checked
        try:
            write_json(self._progress_path, self._progress)
        except OSError as exc:
            self.status(f"Could not save progress: {exc}")
            return
        done = sum(1 for value in self._progress.values() if value)
        self.progress_label.setText(f"{done} notebook(s) marked complete")

    def _open_item(self, item: QTreeWidgetItem, _column: int) -> None:
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_folder(self) -> None:
        if self._root is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._root)))

    def _launch_jupyter(self) -> None:
        jupyter = shutil.which("jupyter")
        if not jupyter:
            QMessageBox.information(
                self,
                "Jupyter is not installed",
                "No 'jupyter' command was found. Install JupyterLab inside the isolated "
                "Furina runtime environment, or open the notebooks in your own editor.",
            )
            return
        if self._root is None:
            return
        try:
            subprocess.Popen(
                [jupyter, "lab", "--notebook-dir", str(self._root)],
                cwd=str(self._root),
            )
            self.status("JupyterLab is starting…")
        except OSError as exc:
            QMessageBox.warning(self, "Could not launch Jupyter", str(exc))
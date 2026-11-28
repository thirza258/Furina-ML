"""Reusable workstation widgets: cards, headers, tables, banners and logs."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCursor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.ui.theme import active_theme


class Card(QFrame):
    def __init__(self, parent: QWidget | None = None, *, subtle: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("subtle" if subtle else "card")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)


class PageHeader(QWidget):
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.title = QLabel(title)
        self.title.setObjectName("pageTitle")
        layout.addWidget(self.title)
        self.subtitle = QLabel(subtitle)
        self.subtitle.setObjectName("pageSubtitle")
        self.subtitle.setWordWrap(True)
        self.subtitle.setVisible(bool(subtitle))
        layout.addWidget(self.subtitle)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def set_subtitle(self, text: str) -> None:
        self.subtitle.setText(text)
        self.subtitle.setVisible(bool(text))


class StatCard(Card):
    def __init__(
        self,
        title: str,
        value: str = "—",
        detail: str = "",
        *,
        accent: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(5)
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("statTitle")
        layout.addWidget(self.title_label)
        self.value_label = QLabel(value)
        self.value_label.setObjectName("statValue")
        layout.addWidget(self.value_label)
        self.detail_label = QLabel(detail)
        self.detail_label.setObjectName("muted")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        self.progress.setVisible(False)
        if accent:
            self.progress.setStyleSheet(
                f"QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}"
            )
        layout.addWidget(self.progress)
        self._accent = accent

    def set_value(self, value: str, detail: str = "", percent: float | None = None) -> None:
        self.value_label.setText(value)
        if detail:
            self.detail_label.setText(detail)
        if percent is None:
            self.progress.setVisible(False)
        else:
            self.progress.setVisible(True)
            self.progress.setValue(int(max(0, min(100, percent))))


class SectionTitle(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)
        layout.addStretch(1)


class InfoBanner(Card):
    """Inline explanation or warning with an optional action."""

    action_clicked = pyqtSignal()

    SEVERITY_COLORS = {
        "info": "info",
        "success": "success",
        "warning": "warning",
        "danger": "danger",
    }

    def __init__(
        self,
        title: str,
        message: str,
        *,
        severity: str = "info",
        action: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, subtle=True)
        theme = active_theme()
        color = getattr(theme, self.SEVERITY_COLORS.get(severity, "info"))
        self.setStyleSheet(
            f"QFrame#subtle {{ background: {theme.surface_alt}; "
            f"border-left: 3px solid {color}; border-radius: 8px; }}"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(2)
        title_label = QLabel(title)
        title_label.setStyleSheet(f"font-weight: 650; color: {color};")
        title_label.setWordWrap(True)
        text.addWidget(title_label)
        self.message = QLabel(message)
        self.message.setWordWrap(True)
        self.message.setObjectName("muted")
        text.addWidget(self.message)
        layout.addLayout(text, 1)
        self.action = QPushButton(action)
        self.action.setVisible(bool(action))
        self.action.clicked.connect(self.action_clicked)
        layout.addWidget(self.action, 0, Qt.AlignmentFlag.AlignTop)


class EmptyState(QWidget):
    def __init__(
        self,
        title: str,
        message: str,
        *,
        action: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 36, 24, 36)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 16px; font-weight: 650;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        message_label = QLabel(message)
        message_label.setObjectName("muted")
        message_label.setWordWrap(True)
        message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        message_label.setMaximumWidth(480)
        layout.addWidget(message_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.button = QPushButton(action)
        self.button.setObjectName("primary")
        self.button.setVisible(bool(action))
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignHCenter)


def make_table(
    headers: Sequence[str],
    *,
    sortable: bool = True,
    stretch_last: bool = True,
    selection: str = "rows",
    parent: QWidget | None = None,
) -> QTableWidget:
    table = QTableWidget(0, len(headers), parent)
    table.setHorizontalHeaderLabels(list(headers))
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setSortingEnabled(sortable)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
        if selection == "rows"
        else QAbstractItemView.SelectionBehavior.SelectItems
    )
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    for index in range(len(headers)):
        header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
    if stretch_last:
        header.setSectionResizeMode(
            len(headers) - 1, QHeaderView.ResizeMode.Stretch
        )
    table.verticalHeader().setDefaultSectionSize(34)
    return table


def set_table_rows(
    table: QTableWidget,
    rows: Iterable[Sequence[Any]],
    *,
    colors: Iterable[str | None] | None = None,
    data: Iterable[Any] | None = None,
) -> None:
    """Replace a table's rows, keeping sorting off while filling."""
    was_sorting = table.isSortingEnabled()
    table.setSortingEnabled(False)
    table.setRowCount(0)
    color_list = list(colors) if colors is not None else []
    data_list = list(data) if data is not None else []
    for row_index, row in enumerate(rows):
        table.insertRow(row_index)
        for column, value in enumerate(row):
            item = QTableWidgetItem("" if value is None else str(value))
            item.setToolTip("" if value is None else str(value))
            if color_list and row_index < len(color_list) and color_list[row_index]:
                item.setForeground(QColor(str(color_list[row_index])))
            else:
                item.setForeground(QColor(active_theme().text))
            if data_list and row_index < len(data_list):
                item.setData(Qt.ItemDataRole.UserRole, data_list[row_index])
            table.setItem(row_index, column, item)
    table.setSortingEnabled(was_sorting)


def set_column_colors(
    table: QTableWidget, column: int, colors: Iterable[str | None]
) -> None:
    """Colour one column (typically the status) without tinting the whole row."""
    for row_index, color in enumerate(colors):
        if not color:
            continue
        item = table.item(row_index, column)
        if item is not None:
            item.setForeground(QColor(str(color)))


def selected_row_data(table: QTableWidget, column: int = 0) -> Any:
    row = table.currentRow()
    if row < 0:
        return None
    item = table.item(row, column)
    return item.data(Qt.ItemDataRole.UserRole) if item else None


def selected_row(table: QTableWidget) -> int:
    return table.currentRow()


class LogViewer(QWidget):
    """Log tail with a bounded buffer, search, error jump and save."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter or search log lines…")
        self.search.setClearButtonEnabled(True)
        self.search.returnPressed.connect(self.find_next)
        toolbar.addWidget(self.search, 1)
        next_button = QPushButton("Next")
        next_button.setObjectName("ghost")
        next_button.clicked.connect(self.find_next)
        toolbar.addWidget(next_button)
        error_button = QPushButton("Jump to error")
        error_button.setObjectName("ghost")
        error_button.clicked.connect(self.find_error)
        toolbar.addWidget(error_button)
        save_button = QPushButton("Save")
        save_button.setObjectName("ghost")
        save_button.clicked.connect(self.save)
        toolbar.addWidget(save_button)
        layout.addLayout(toolbar)
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(5000)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont("JetBrains Mono")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        self.view.setFont(font)
        layout.addWidget(self.view, 1)
        self._path = None
        self._lines: list[str] = []

    def set_lines(self, lines: Iterable[str], *, scroll: bool = True) -> None:
        self._lines = list(lines)
        self.view.setPlainText("\n".join(self._lines))
        if scroll and self._lines:
            self.view.moveCursor(QTextCursor.MoveOperation.End)

    def append_line(self, line: str) -> None:
        self._lines.append(line)
        if len(self._lines) > 5000:
            self._lines = self._lines[-5000:]
        self.view.appendPlainText(line)
        scrollbar = self.view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def set_path(self, path: Any) -> None:
        self._path = path

    def find_next(self) -> None:
        needle = self.search.text().strip()
        if not needle:
            return
        found = self.view.find(needle)
        if not found:
            cursor = self.view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.Start)
            self.view.setTextCursor(cursor)
            self.view.find(needle)

    def find_error(self) -> None:
        self.search.setText("ERROR")
        self.view.moveCursor(QTextCursor.MoveOperation.Start)
        self.find_next()

    def save(self) -> None:
        from PyQt6.QtWidgets import QFileDialog, QMessageBox

        path, _ = QFileDialog.getSaveFileName(
            self, "Save log", "furina-training.log", "Log files (*.log *.txt)"
        )
        if not path:
            return
        try:
            from pathlib import Path

            Path(path).write_text("\n".join(self._lines), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))


class KeyValueRow(QWidget):
    def __init__(self, label: str, value: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        self.label = QLabel(label)
        self.label.setObjectName("muted")
        self.label.setMinimumWidth(130)
        self.value = QLabel(value or "—")
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.value.setWordWrap(True)
        self.value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.value.setToolTip(value or "")
        layout.addWidget(self.label, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.value, 1)

    def set_value(self, value: str) -> None:
        self.value.setText(value or "—")
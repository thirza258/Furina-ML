"""Base page and small layout helpers."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext


class BasePage(QWidget):
    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._built = False
        self._build()

    def _build(self) -> None:  # pragma: no cover - overridden
        pass

    def refresh(self) -> None:
        pass

    def on_show(self) -> None:
        self.refresh()

    def require_project(self) -> Any:
        from PyQt6.QtWidgets import QMessageBox

        if self.context.active_project is None:
            QMessageBox.information(
                self,
                "No project selected",
                "Create or open a project first. Projects keep datasets, experiments, "
                "models and artifacts together.",
            )
            return None
        return self.context.active_project

    def status(self, message: str, timeout: int = 5000) -> None:
        window = self.window()
        if hasattr(window, "statusBar"):
            window.statusBar().showMessage(message, timeout)


def scroll_page(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


def content_layout(widget: QWidget, *, margins: int = 24, spacing: int = 16) -> QVBoxLayout:
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(spacing)
    return layout


def header_row(title: str, subtitle: str = "") -> tuple[QWidget, QHBoxLayout]:
    from app.ui.widgets.common import PageHeader

    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    header = PageHeader(title, subtitle)
    layout.addWidget(header, 1)
    actions = QHBoxLayout()
    actions.setSpacing(8)
    layout.addLayout(actions)
    return widget, actions


def section_card(title: str = "", content: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    from app.ui.widgets.common import Card

    card = Card()
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 14, 16, 16)
    layout.setSpacing(10)
    if title:
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)
    if content is not None:
        layout.addWidget(content)
    return card, layout
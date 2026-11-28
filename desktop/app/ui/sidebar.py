"""Collapsible workstation sidebar."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.ui.icons import icon
from app.ui.theme import active_theme

NAV_ICONS = {
    "dashboard": "dashboard",
    "projects": "projects",
    "datasets": "datasets",
    "models": "models",
    "training": "training",
    "experiments": "experiments",
    "evaluation": "evaluation",
    "inference": "inference",
    "artifacts": "artifacts",
    "monitoring": "monitoring",
    "academy": "academy",
    "diagnostics": "diagnostics",
    "settings": "settings",
}

NAV_ITEMS = (
    ("dashboard", "Dashboard", "dashboard"),
    ("projects", "Projects", "projects"),
    ("datasets", "Datasets", "datasets"),
    ("models", "Models", "models"),
    ("training", "Training", "training"),
    ("experiments", "Experiments", "experiments"),
    ("evaluation", "Evaluation", "evaluation"),
    ("inference", "Inference", "inference"),
    ("artifacts", "Artifacts", "artifacts"),
    ("monitoring", "Monitoring", "monitoring"),
    ("academy", "Academy", "academy"),
    ("diagnostics", "Diagnostics", "diagnostics"),
)


class Sidebar(QFrame):
    navigate = pyqtSignal(str)
    collapse_changed = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar")
        theme = active_theme()
        self.setStyleSheet(
            f"QFrame#sidebar {{ background: {theme.surface}; "
            f"border-right: 1px solid {theme.border}; }}"
            f"QFrame#sidebar QLabel#brand {{ color: {theme.text}; font-weight: 700; "
            f"font-size: 14px; }}"
        )
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self._collapsed = False
        self._buttons: dict[str, QToolButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 14, 10, 10)
        layout.setSpacing(3)

        brand = QWidget()
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(6, 0, 4, 8)
        brand_layout.setSpacing(9)
        self.mark = QLabel("F")
        self.mark.setFixedSize(28, 28)
        self.mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mark.setStyleSheet(
            f"background: {theme.accent_soft}; color: {theme.accent}; "
            f"border-radius: 8px; font-weight: 800; font-size: 15px;"
        )
        brand_layout.addWidget(self.mark)
        self.brand_label = QLabel("Furina-ML")
        self.brand_label.setObjectName("brand")
        brand_layout.addWidget(self.brand_label, 1)
        layout.addWidget(brand)

        for key, label, icon_name in NAV_ITEMS:
            button = self._make_button(key, label, icon_name)
            layout.addWidget(button)
        layout.addStretch(1)

        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet(f"background: {theme.border};")
        layout.addWidget(separator)
        self.settings_button = self._make_button("settings", "Settings", "settings")
        layout.addWidget(self.settings_button)
        self.help_button = self._make_button("help", "Help", "help")
        self.help_button.setCheckable(False)
        self.help_button.clicked.connect(lambda: self.navigate.emit("help"))
        layout.addWidget(self.help_button)

        self.collapse_button = QToolButton()
        self.collapse_button.setToolTip("Collapse sidebar")
        self.collapse_button.setIcon(icon("back", theme.text_muted))
        self.collapse_button.clicked.connect(self.toggle_collapsed)
        layout.addWidget(self.collapse_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.setFixedWidth(212)
        self._settings = (theme,)

    def _make_button(self, key: str, label: str, icon_name: str) -> QToolButton:
        theme = active_theme()
        button = QToolButton()
        button.setCheckable(key not in ("help",))
        button.setText(f"  {label}")
        button.setIcon(icon(icon_name, theme.text_muted))
        button.setIconSize(QSize(18, 18))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setFixedHeight(36)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.setProperty("navKey", key)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if key not in ("help",):
            self._group.addButton(button)
            self._buttons[key] = button
            button.clicked.connect(lambda _checked=False, k=key: self.navigate.emit(k))
        return button

    def set_active(self, key: str) -> None:
        button = self._buttons.get(key)
        if button is None:
            if key == "settings":
                self._group.setExclusive(False)
                for candidate in self._buttons.values():
                    candidate.setChecked(False)
                self._group.setExclusive(True)
                self.settings_button.setChecked(True)
            return
        self.settings_button.setChecked(False)
        button.setChecked(True)
        theme = active_theme()
        for name, candidate in self._buttons.items():
            color = theme.accent if name == key else theme.text_muted
            candidate.setIcon(icon(NAV_ICONS.get(name, "dashboard"), color))
        button.setIcon(icon(NAV_ICONS.get(key, "dashboard"), theme.accent))

    def refresh_theme(self) -> None:
        theme = active_theme()
        self.setStyleSheet(
            f"QFrame#sidebar {{ background: {theme.surface}; "
            f"border-right: 1px solid {theme.border}; }}"
            f"QFrame#sidebar QLabel#brand {{ color: {theme.text}; font-weight: 700; "
            f"font-size: 14px; }}"
        )
        self.mark.setStyleSheet(
            f"background: {theme.accent_soft}; color: {theme.accent}; "
            f"border-radius: 8px; font-weight: 800; font-size: 15px;"
        )
        active_key = next(
            (key for key, button in self._buttons.items() if button.isChecked()), ""
        )
        for key, label, icon_name in NAV_ITEMS:
            button = self._buttons.get(key)
            if button is None:
                continue
            button.setIcon(
                icon(icon_name, theme.accent if key == active_key else theme.text_muted)
            )
        self.settings_button.setIcon(
            icon("settings", theme.accent if self.settings_button.isChecked() else theme.text_muted)
        )
        self.help_button.setIcon(icon("help", theme.text_muted))
        self.collapse_button.setIcon(
            icon("play" if self._collapsed else "back", theme.text_muted)
        )

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        if collapsed == self._collapsed:
            return
        self._collapsed = collapsed
        for button in [*self._buttons.values(), self.settings_button, self.help_button]:
            button.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonIconOnly
                if collapsed
                else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            button.setFixedHeight(38)
            button.setToolTip(
                next(
                    (
                        item[1]
                        for item in NAV_ITEMS
                        if item[0] == button.property("navKey")
                    ),
                    "",
                )
            )
        self.brand_label.setVisible(not collapsed)
        self.collapse_button.setIcon(
            icon("play" if collapsed else "back", active_theme().text_muted)
        )
        self.collapse_button.setToolTip(
            "Expand sidebar" if collapsed else "Collapse sidebar"
        )
        self.setFixedWidth(62 if collapsed else 212)
        self.collapse_changed.emit(collapsed)
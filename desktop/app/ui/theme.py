"""Dark/light/system theme for the workstation UI."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    mode: str
    dark: bool
    bg: str
    surface: str
    surface_alt: str
    elevated: str
    border: str
    border_strong: str
    text: str
    text_muted: str
    text_faint: str
    accent: str
    accent_hover: str
    accent_soft: str
    success: str
    warning: str
    danger: str
    info: str
    chart_1: str
    chart_2: str
    chart_3: str
    chart_4: str


DARK = Theme(
    mode="dark",
    dark=True,
    bg="#0b111c",
    surface="#111a29",
    surface_alt="#162135",
    elevated="#1b2940",
    border="#24334c",
    border_strong="#334866",
    text="#e8eef8",
    text_muted="#9aabc4",
    text_faint="#6c7f9c",
    accent="#3ddc97",
    accent_hover="#62e9ae",
    accent_soft="#123b31",
    success="#3ddc97",
    warning="#f3b95f",
    danger="#ff6b81",
    info="#6fb4ff",
    chart_1="#3ddc97",
    chart_2="#6fb4ff",
    chart_3="#f3b95f",
    chart_4="#c792ea",
)

LIGHT = Theme(
    mode="light",
    dark=False,
    bg="#f3f6fb",
    surface="#ffffff",
    surface_alt="#edf2f9",
    elevated="#ffffff",
    border="#d8e1ee",
    border_strong="#bcc9da",
    text="#16233a",
    text_muted="#5b6b83",
    text_faint="#8493a8",
    accent="#0c8f6a",
    accent_hover="#0aa77b",
    accent_soft="#dcf5ec",
    success="#0c8f6a",
    warning="#a56a08",
    danger="#c43653",
    info="#1d6fce",
    chart_1="#0c8f6a",
    chart_2="#1d6fce",
    chart_3="#a56a08",
    chart_4="#7c4dbe",
)


def system_is_dark() -> bool:
    app = QApplication.instance()
    if app is not None:
        try:
            hints = app.styleHints()
            scheme = hints.colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return True
            if scheme == Qt.ColorScheme.Light:
                return False
        except (AttributeError, RuntimeError):
            pass
    palette = app.palette() if app is not None else QPalette()
    return palette.color(QPalette.ColorRole.Window).lightness() < 128


def palette_for(mode: str) -> Theme:
    resolved = "dark" if system_is_dark() else "light" if mode == "system" else mode
    return DARK if resolved == "dark" else LIGHT


def build_stylesheet(theme: Theme) -> str:
    return f"""
    * {{
        font-family: "Inter", "Segoe UI", "SF Pro Text", "Noto Sans", sans-serif;
        outline: none;
    }}
    QMainWindow, QDialog, QWizard {{
        background: {theme.bg};
        color: {theme.text};
    }}
    QWidget {{
        color: {theme.text};
        font-size: 13px;
    }}
    QScrollArea, QScrollArea > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}
    QFrame#card, QFrame#panel, QWidget#card {{
        background: {theme.surface};
        border: 1px solid {theme.border};
        border-radius: 12px;
    }}
    QFrame#subtle {{
        background: {theme.surface_alt};
        border: 1px solid {theme.border};
        border-radius: 10px;
    }}
    QLabel#pageTitle {{
        font-size: 24px;
        font-weight: 700;
        color: {theme.text};
    }}
    QLabel#pageSubtitle {{
        font-size: 13px;
        color: {theme.text_muted};
    }}
    QLabel#sectionTitle {{
        font-size: 14px;
        font-weight: 650;
        color: {theme.text};
    }}
    QLabel#muted {{
        color: {theme.text_muted};
    }}
    QLabel#faint {{
        color: {theme.text_faint};
    }}
    QLabel#statValue {{
        font-size: 21px;
        font-weight: 700;
        color: {theme.text};
    }}
    QLabel#statTitle {{
        font-size: 11px;
        font-weight: 600;
        color: {theme.text_muted};
        letter-spacing: 0.5px;
    }}
    QLabel#mono {{
        font-family: "JetBrains Mono", "Cascadia Code", "SF Mono", Consolas, monospace;
    }}
    QPushButton {{
        background: {theme.surface_alt};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 7px 14px;
        color: {theme.text};
        font-weight: 550;
    }}
    QPushButton:hover {{
        background: {theme.elevated};
        border-color: {theme.border_strong};
    }}
    QPushButton:pressed {{
        background: {theme.border};
    }}
    QPushButton:disabled {{
        color: {theme.text_faint};
        background: {theme.surface};
        border-color: {theme.border};
    }}
    QPushButton#primary {{
        background: {theme.accent};
        color: {"#04140d" if theme.dark else "#ffffff"};
        border: 1px solid transparent;
    }}
    QPushButton#primary:hover {{
        background: {theme.accent_hover};
    }}
    QPushButton#danger {{
        color: {theme.danger};
        border-color: {theme.danger};
        background: transparent;
    }}
    QPushButton#danger:hover {{
        background: {theme.danger};
        color: {"#1a0a0e" if theme.dark else "#ffffff"};
    }}
    QPushButton#ghost {{
        background: transparent;
        border: 1px solid transparent;
        color: {theme.text_muted};
        padding: 5px 8px;
    }}
    QPushButton#ghost:hover {{
        background: {theme.surface_alt};
        color: {theme.text};
    }}
    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background: {theme.surface_alt};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 6px 9px;
        color: {theme.text};
        selection-background-color: {theme.accent_soft};
        selection-color: {theme.text};
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus,
    QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {theme.accent};
    }}
    QComboBox QAbstractItemView {{
        background: {theme.elevated};
        border: 1px solid {theme.border};
        selection-background-color: {theme.accent_soft};
        color: {theme.text};
        padding: 4px;
        outline: none;
    }}
    QCheckBox, QRadioButton {{
        spacing: 8px;
        color: {theme.text};
    }}
    QCheckBox::indicator, QRadioButton::indicator {{
        width: 16px;
        height: 16px;
    }}
    QCheckBox::indicator:unchecked {{
        border: 1px solid {theme.border_strong};
        background: {theme.surface_alt};
        border-radius: 4px;
    }}
    QCheckBox::indicator:checked {{
        border: 1px solid {theme.accent};
        background: {theme.accent};
        border-radius: 4px;
    }}
    QGroupBox {{
        border: 1px solid {theme.border};
        border-radius: 10px;
        margin-top: 16px;
        padding: 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
        color: {theme.text_muted};
    }}
    QTableView, QTableWidget, QTreeWidget, QListWidget {{
        background: {theme.surface};
        alternate-background-color: {theme.surface_alt};
        border: 1px solid {theme.border};
        border-radius: 10px;
        gridline-color: {theme.border};
        selection-background-color: {theme.accent_soft};
        selection-color: {theme.text};
    }}
    QTableView::item, QTableWidget::item {{
        padding: 7px 8px;
        border-bottom: 1px solid {theme.border};
    }}
    QHeaderView::section {{
        background: {theme.surface_alt};
        color: {theme.text_muted};
        border: none;
        border-bottom: 1px solid {theme.border};
        padding: 7px 8px;
        font-weight: 600;
        font-size: 11px;
    }}
    QTableCornerButton::section {{
        background: {theme.surface_alt};
        border: none;
    }}
    QTabWidget::pane {{
        border: 1px solid {theme.border};
        border-radius: 10px;
        background: {theme.surface};
        top: -1px;
    }}
    QTabBar::tab {{
        background: transparent;
        color: {theme.text_muted};
        padding: 8px 14px;
        border-bottom: 2px solid transparent;
    }}
    QTabBar::tab:selected {{
        color: {theme.text};
        border-bottom: 2px solid {theme.accent};
    }}
    QTabBar::tab:hover {{
        color: {theme.text};
    }}
    QProgressBar {{
        background: {theme.surface_alt};
        border: none;
        border-radius: 5px;
        height: 8px;
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background: {theme.accent};
        border-radius: 5px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {theme.border_strong};
        border-radius: 5px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {theme.text_faint};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {theme.border_strong};
        border-radius: 5px;
        min-width: 28px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QSplitter::handle {{
        background: {theme.border};
    }}
    QSplitter::handle:horizontal {{
        width: 1px;
    }}
    QToolTip {{
        background: {theme.elevated};
        color: {theme.text};
        border: 1px solid {theme.border_strong};
        padding: 6px 8px;
        border-radius: 6px;
    }}
    QStatusBar {{
        background: {theme.surface};
        color: {theme.text_muted};
        border-top: 1px solid {theme.border};
    }}
    QMenu {{
        background: {theme.elevated};
        border: 1px solid {theme.border_strong};
        border-radius: 8px;
        padding: 6px;
    }}
    QMenu::item {{
        padding: 6px 22px 6px 12px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background: {theme.accent_soft};
    }}
    QToolButton {{
        background: transparent;
        border: none;
        border-radius: 8px;
        padding: 8px 10px;
        color: {theme.text_muted};
        text-align: left;
    }}
    QToolButton:hover {{
        background: {theme.surface_alt};
        color: {theme.text};
    }}
    QToolButton:checked {{
        background: {theme.accent_soft};
        color: {theme.accent};
        font-weight: 600;
    }}
    QDockWidget {{
        color: {theme.text};
        titlebar-close-icon: none;
    }}
    QWizardPage {{
        background: {theme.bg};
    }}
    QRadioButton#platformCard {{
        background: {theme.surface};
        border: 1px solid {theme.border};
        border-radius: 12px;
        padding: 16px;
        font-weight: 600;
    }}
    QRadioButton#platformCard:checked {{
        border: 2px solid {theme.accent};
        background: {theme.accent_soft};
    }}
    """


def apply_theme(app: QApplication, mode: str) -> Theme:
    theme = palette_for(mode)
    app.setStyle("Fusion")
    app.setStyleSheet(build_stylesheet(theme))
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(theme.bg))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Base, QColor(theme.surface))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(theme.surface_alt))
    palette.setColor(QPalette.ColorRole.Text, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(theme.surface_alt))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(theme.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#04140d" if theme.dark else "#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(theme.elevated))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(theme.text))
    app.setPalette(palette)
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    app.setProperty("furinaTheme", theme.mode)
    return theme

def active_theme() -> Theme:
    app = QApplication.instance()
    mode = str(app.property("furinaTheme") or "") if app is not None else ""
    if mode == "dark":
        return DARK
    if mode == "light":
        return LIGHT
    return DARK if system_is_dark() else LIGHT

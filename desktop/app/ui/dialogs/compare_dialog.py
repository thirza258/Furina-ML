"""Side-by-side experiment comparison."""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)


class CompareDialog(QDialog):
    def __init__(self, comparison: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare experiments")
        self.resize(920, 620)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        names = comparison.get("names") or []
        intro = QLabel(
            f"Comparing {len(names)} experiments. Differences in configuration and "
            "held-out metrics are shown side by side."
        )
        intro.setObjectName("muted")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        rows = comparison.get("rows") or []
        table = QTableWidget(len(rows), len(names) + 1, self)
        table.setHorizontalHeaderLabels(["Property", *[str(name) for name in names]])
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setShowGrid(False)
        for row_index, row in enumerate(rows):
            from PyQt6.QtWidgets import QTableWidgetItem

            table.setItem(row_index, 0, QTableWidgetItem(str(row.get("label"))))
            for column_index, value in enumerate(row.get("values") or []):
                table.setItem(
                    row_index, column_index + 1, QTableWidgetItem(str(value))
                )
        table.resizeColumnsToContents()
        header = table.horizontalHeader()
        header.setStretchLastSection(True)
        layout.addWidget(table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
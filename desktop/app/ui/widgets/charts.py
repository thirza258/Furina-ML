"""Lightweight realtime line charts drawn with QPainter.

PyQt6-Charts is a separate dependency; a custom widget keeps the release
bundle smaller and gives the dense monitor look the UI needs. Sampling is
throttled by the pages, not by this widget.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from app.ui.theme import active_theme


class LineChart(QWidget):
    def __init__(
        self,
        *,
        max_points: int = 120,
        y_suffix: str = "",
        height: int = 150,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.max_points = max(8, int(max_points))
        self.y_suffix = y_suffix
        self._series: dict[str, deque[float]] = {}
        self._colors: dict[str, str] = {}
        self._order: list[str] = []
        self._empty_text = "No data yet"
        self.setMinimumHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def add_series(self, name: str, color: str = "") -> None:
        if name not in self._series:
            self._series[name] = deque(maxlen=self.max_points)
            theme = active_theme()
            palette = [theme.chart_1, theme.chart_2, theme.chart_3, theme.chart_4]
            self._colors[name] = color or palette[len(self._order) % len(palette)]
            self._order.append(name)

    def append(self, name: str, value: float) -> None:
        self.add_series(name)
        try:
            self._series[name].append(float(value))
        except (TypeError, ValueError):
            return
        self.update()

    def set_values(self, name: str, values: Iterable[float]) -> None:
        self.add_series(name)
        self._series[name] = deque(
            [float(value) for value in values], maxlen=self.max_points
        )
        self.update()

    def clear(self) -> None:
        for series in self._series.values():
            series.clear()
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def set_max_points(self, points: int) -> None:
        self.max_points = max(8, int(points))
        for name, series in list(self._series.items()):
            self._series[name] = deque(series, maxlen=self.max_points)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        del event
        theme = active_theme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        legend_width = 0
        if self._order:
            legend_font = QFont(self.font())
            legend_font.setPointSize(max(8, self.font().pointSize() - 1))
            painter.setFont(legend_font)
            for name in self._order:
                legend_width += painter.fontMetrics().horizontalAdvance(name) + 24
        plot = QRectF(
            rect.left() + 52,
            rect.top() + 22,
            max(10, rect.width() - 58),
            max(10, rect.height() - 34),
        )
        values = [value for series in self._series.values() for value in series]
        if not values:
            painter.setPen(QColor(theme.text_faint))
            painter.setFont(self.font())
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, self._empty_text)
            painter.end()
            return

        low = min(values)
        high = max(values)
        if high == low:
            high = low + 1.0
        span = high - low
        high += span * 0.08
        low = max(0.0, low - span * 0.08) if low >= 0 else low - span * 0.08
        span = high - low

        grid_pen = QPen(QColor(theme.border), 1)
        label_font = QFont(self.font())
        label_font.setPointSize(max(8, self.font().pointSize() - 2))
        painter.setFont(label_font)
        for step in range(4):
            y = plot.top() + plot.height() * step / 3
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            value = high - (high - low) * step / 3
            decimals = (
                0
                if span >= 10
                else 1
                if span >= 1
                else 2
                if span >= 0.05
                else 3
            )
            text = f"{value:.{decimals}f}{self.y_suffix}"
            painter.setPen(QColor(theme.text_faint))
            painter.drawText(
                QRectF(rect.left(), y - 7, 46, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                text,
            )

        painter.setFont(self.font())
        legend_x = plot.left()
        for name in self._order:
            color = QColor(self._colors[name])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(legend_x + 4, plot.top() - 12), 3.5, 3.5)
            painter.setPen(QColor(theme.text_muted))
            painter.drawText(
                QPointF(legend_x + 11, plot.top() - 8),
                name,
            )
            legend_x += painter.fontMetrics().horizontalAdvance(name) + 24

        for name in self._order:
            series = list(self._series[name])
            if not series:
                continue
            color = QColor(self._colors[name])
            pen = QPen(color, 1.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            path = QPainterPath()
            count = len(series)
            for index, value in enumerate(series):
                x = plot.left() + (plot.width() * index / max(1, self.max_points - 1))
                if count < self.max_points:
                    x = plot.left() + (plot.width() * index / max(1, count - 1))
                y = plot.bottom() - plot.height() * (value - low) / span
                point = QPointF(x, y)
                if index == 0:
                    path.moveTo(point)
                else:
                    path.lineTo(point)
            painter.drawPath(path)
            # Soft fill under a single-series chart makes trends easier to scan.
            if len(self._order) == 1 and count > 1:
                fill = QPainterPath(path)
                fill.lineTo(QPointF(x, plot.bottom()))
                fill.lineTo(QPointF(plot.left(), plot.bottom()))
                fill.closeSubpath()
                translucent = QColor(color)
                translucent.setAlpha(30)
                painter.fillPath(fill, translucent)
        painter.end()


class Sparkline(QWidget):
    def __init__(self, color: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: deque[float] = deque(maxlen=60)
        self.color = color
        self.setFixedHeight(28)
        self.setMinimumWidth(80)

    def append(self, value: float) -> None:
        try:
            self.values.append(float(value))
        except (TypeError, ValueError):
            return
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        if len(self.values) < 2:
            return
        theme = active_theme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        high = max(self.values)
        low = min(self.values)
        span = high - low or 1.0
        color = QColor(self.color or theme.accent)
        pen = QPen(color, 1.4)
        painter.setPen(pen)
        path = QPainterPath()
        width = max(1, self.width() - 4)
        height = max(1, self.height() - 4)
        for index, value in enumerate(self.values):
            x = 2 + width * index / max(1, len(self.values) - 1)
            y = 2 + height * (1 - (value - low) / span)
            if index == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.drawPath(path)
        painter.end()
"""Vector icons drawn with QPainter.

Shipping icons as code means the frozen builds need no asset pipeline and the
icons follow the active theme colour. Every glyph is a simple geometric mark;
the sidebar pairs each with a text label, so meaning never depends on colour
or icon literacy alone.
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QBrush,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import QApplication


def _size() -> int:
    return 22 * _dpr()


def _paint(name: str, color: str, scale: int) -> QPixmap:
    pixmap = QPixmap(_size(), _size())
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(scale)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    c = 11.0

    if name == "dashboard":
        for x, y, w, h in ((3, 3, 7, 8), (12, 3, 7, 5), (3, 13, 7, 6), (12, 10, 7, 9)):
            painter.drawRoundedRect(QRectF(x, y, w, h), 2, 2)
    elif name == "projects":
        path = QPainterPath()
        path.moveTo(3, 7)
        path.lineTo(9, 7)
        path.lineTo(11, 9)
        path.lineTo(19, 9)
        path.lineTo(19, 18)
        path.lineTo(3, 18)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(3, 7), QPointF(3, 5))
    elif name == "datasets":
        painter.drawEllipse(QRectF(3, 3, 16, 5))
        painter.drawArc(QRectF(3, 12, 16, 5), 180 * 16, 180 * 16)
        painter.drawLine(QPointF(3, 5.5), QPointF(3, 14.5))
        painter.drawLine(QPointF(19, 5.5), QPointF(19, 14.5))
    elif name == "models":
        path = QPainterPath()
        path.moveTo(11, 3)
        path.lineTo(19, 7)
        path.lineTo(19, 15)
        path.lineTo(11, 19)
        path.lineTo(3, 15)
        path.lineTo(3, 7)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(3, 7), QPointF(11, 11))
        painter.drawLine(QPointF(19, 7), QPointF(11, 11))
        painter.drawLine(QPointF(11, 11), QPointF(11, 19))
    elif name == "training":
        painter.drawLine(QPointF(3, 18), QPointF(3, 13))
        painter.drawLine(QPointF(8, 18), QPointF(8, 8))
        painter.drawLine(QPointF(13, 18), QPointF(13, 11))
        painter.drawLine(QPointF(18, 18), QPointF(18, 4))
    elif name == "experiments":
        painter.drawEllipse(QRectF(4, 4, 14, 14))
        painter.drawLine(QPointF(11, 4), QPointF(11, 11))
        painter.drawLine(QPointF(11, 11), QPointF(17, 15))
    elif name == "evaluation":
        path = QPainterPath()
        path.moveTo(4, 17)
        path.lineTo(8, 11)
        path.lineTo(12, 14)
        path.lineTo(18, 5)
        painter.drawPath(path)
        painter.drawLine(QPointF(14, 5), QPointF(18, 5))
        painter.drawLine(QPointF(18, 5), QPointF(18, 9))
    elif name == "inference":
        path = QPainterPath()
        path.moveTo(4, 4)
        path.lineTo(18, 11)
        path.lineTo(4, 18)
        path.lineTo(7, 11)
        path.closeSubpath()
        painter.drawPath(path)
    elif name == "artifacts":
        painter.drawRoundedRect(QRectF(4, 6, 14, 12), 2, 2)
        painter.drawLine(QPointF(7, 6), QPointF(7, 4))
        painter.drawLine(QPointF(11, 6), QPointF(11, 3))
        painter.drawLine(QPointF(15, 6), QPointF(15, 4))
    elif name == "monitoring":
        path = QPainterPath()
        path.moveTo(3, 12)
        path.lineTo(7, 12)
        path.lineTo(9, 6)
        path.lineTo(13, 17)
        path.lineTo(15, 12)
        path.lineTo(19, 12)
        painter.drawPath(path)
    elif name == "academy":
        painter.drawLine(QPointF(3, 7), QPointF(11, 3))
        painter.drawLine(QPointF(11, 3), QPointF(19, 7))
        painter.drawLine(QPointF(11, 3), QPointF(11, 11))
        painter.drawLine(QPointF(5, 9), QPointF(5, 15))
        painter.drawLine(QPointF(17, 9), QPointF(17, 15))
        painter.drawArc(QRectF(5, 12, 12, 7), 180 * 16, 180 * 16)
    elif name == "diagnostics":
        painter.drawEllipse(QRectF(4, 4, 14, 14))
        painter.drawLine(QPointF(9, 11), QPointF(11, 13))
        painter.drawLine(QPointF(11, 13), QPointF(14, 8))
        painter.drawLine(QPointF(11, 1.5), QPointF(11, 3.5))
        painter.drawLine(QPointF(11, 18.5), QPointF(11, 20.5))
    elif name == "settings":
        painter.drawEllipse(QRectF(7.5, 7.5, 7, 7))
        for angle in range(0, 360, 45):
            import math

            x = c + 8.2 * math.cos(math.radians(angle))
            y = c + 8.2 * math.sin(math.radians(angle))
            painter.drawPoint(QPointF(x, y))
    elif name == "help":
        painter.drawEllipse(QRectF(4, 4, 14, 14))
        painter.drawArc(QRectF(8, 6.5, 6, 6), 200 * 16, 160 * 16)
        painter.drawPoint(QPointF(11, 16))
    elif name == "back":
        painter.drawLine(QPointF(17, 11), QPointF(5, 11))
        painter.drawLine(QPointF(5, 11), QPointF(10, 6))
        painter.drawLine(QPointF(5, 11), QPointF(10, 16))
    elif name == "refresh":
        painter.drawArc(QRectF(4, 4, 14, 14), 40 * 16, 290 * 16)
        painter.drawLine(QPointF(16, 2.5), QPointF(16.5, 7))
        painter.drawLine(QPointF(16.5, 7), QPointF(12, 6.5))
    elif name == "plus":
        painter.drawLine(QPointF(11, 4), QPointF(11, 18))
        painter.drawLine(QPointF(4, 11), QPointF(18, 11))
    elif name == "play":
        path = QPainterPath()
        path.moveTo(6, 4)
        path.lineTo(17, 11)
        path.lineTo(6, 18)
        path.closeSubpath()
        painter.drawPath(path)
    elif name == "stop":
        painter.drawRoundedRect(QRectF(5, 5, 12, 12), 2, 2)
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(3, 6)
        path.lineTo(9, 6)
        path.lineTo(11, 8)
        path.lineTo(19, 8)
        path.lineTo(19, 17)
        path.lineTo(3, 17)
        path.closeSubpath()
        painter.drawPath(path)
    else:
        painter.drawEllipse(QRectF(5, 5, 12, 12))
    painter.end()
    return pixmap


def _dpr() -> int:
    app = QApplication.instance()
    if app is not None:
        try:
            screen = app.primaryScreen()
            return max(2, int(screen.devicePixelRatio() if screen else 2))
        except Exception:  # noqa: BLE001
            return 2
    return 2


def icon(name: str, color: str = "#9aabc4") -> QIcon:
    scale = _dpr()
    result = QIcon()
    for color_name in (color,):
        result.addPixmap(_paint(name, color_name, scale))
    return result


def app_icon() -> QIcon:
    """A rounded badge with the Furina mark, used by the window and tray."""
    result = QIcon()
    for size in (16, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gradient = QLinearGradient(0, 0, size, size)
        gradient.setColorAt(0.0, QColor("#123527"))
        gradient.setColorAt(1.0, QColor("#07121b"))
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(QColor("#3ddc97"), max(1.0, size * 0.035)))
        radius = size * 0.24
        painter.drawRoundedRect(QRectF(1, 1, size - 2, size - 2), radius, radius)
        pen = QPen(QColor("#3ddc97"), max(1.6, size * 0.085))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        left = size * 0.33
        top = size * 0.27
        bottom = size * 0.73
        painter.drawLine(QPointF(left, top), QPointF(left, bottom))
        painter.drawLine(QPointF(left, top), QPointF(size * 0.66, top))
        painter.drawLine(QPointF(left, (top + bottom) / 2), QPointF(size * 0.58, (top + bottom) / 2))
        painter.setBrush(QColor("#f3b95f"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(size * 0.68, size * 0.43), size * 0.045, size * 0.045)
        painter.end()
        result.addPixmap(pixmap)
    return result
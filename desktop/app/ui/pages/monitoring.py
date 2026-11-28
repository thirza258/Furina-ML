"""F30 — Resource monitoring with throttled sampling and a bounded window."""

from __future__ import annotations

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from app.context import AppContext
from app.core.paths import human_size
from app.local.gpu import snapshot
from app.ui.pages.base import BasePage, content_layout, scroll_page
from app.ui.widgets.charts import LineChart
from app.ui.widgets.common import Card, PageHeader, StatCard, make_table, set_table_rows


class MonitoringPage(BasePage):
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        layout = content_layout(content, spacing=14)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Monitoring",
            "Live CPU, memory, GPU and storage. Sampling is throttled while this page is open.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.range_combo = QComboBox()
        self.range_combo.addItem("Last 1 minute", 60)
        self.range_combo.addItem("Last 5 minutes", 300)
        self.range_combo.addItem("Last 15 minutes", 900)
        self.range_combo.setCurrentIndex(1)
        self.range_combo.currentIndexChanged.connect(self._range_changed)
        header_layout.addWidget(self.range_combo)
        layout.addWidget(header)

        cards = QGridLayout()
        cards.setSpacing(12)
        self.cpu_card = StatCard("CPU", "—", "")
        self.ram_card = StatCard("Memory", "—", "")
        self.gpu_card = StatCard("GPU", "—", "")
        self.disk_card = StatCard("Workspace disk", "—", "")
        for index, card in enumerate(
            (self.cpu_card, self.ram_card, self.gpu_card, self.disk_card)
        ):
            cards.addWidget(card, 0, index)
        layout.addLayout(cards)

        charts = QGridLayout()
        charts.setSpacing(12)
        self.cpu_chart = self._chart_card(charts, 0, 0, "CPU utilization", "%")
        self.ram_chart = self._chart_card(charts, 0, 1, "Memory utilization", "%")
        self.gpu_chart = self._chart_card(charts, 1, 0, "GPU utilization and VRAM", "%")
        self.disk_chart = self._chart_card(charts, 1, 1, "Disk utilization", "%")
        self.cpu_chart.add_series("CPU", self._accent())
        self.ram_chart.add_series("RAM", "#f3b95f")
        self.gpu_chart.add_series("GPU utilization", "#6fb4ff")
        self.gpu_chart.add_series("VRAM", "#c792ea")
        self.disk_chart.add_series("Disk", "#c792ea")
        layout.addLayout(charts)

        process_card = Card()
        process_layout = QVBoxLayout(process_card)
        process_layout.setContentsMargins(16, 14, 16, 16)
        process_title = QLabel("Top processes by memory")
        process_title.setObjectName("sectionTitle")
        process_layout.addWidget(process_title)
        self.processes = make_table(["Process", "PID", "RSS (MB)"], sortable=False)
        self.processes.setMinimumHeight(140)
        process_layout.addWidget(self.processes)
        self.note = QLabel(
            "Sampling every few seconds is intentional: a monitor that polls hundreds of "
            "times per second would steal resources from the training run it measures."
        )
        self.note.setObjectName("faint")
        self.note.setWordWrap(True)
        process_layout.addWidget(self.note)
        layout.addWidget(process_card)
        layout.addStretch(1)
        outer.addWidget(scroll_page(content))

        self._timer = QTimer(self)
        self._timer.setInterval(max(1000, self.context.config.monitor_interval_ms))
        self._timer.timeout.connect(self._sample)
        self._range_changed()

    def _accent(self) -> str:
        from app.ui.theme import active_theme

        return active_theme().accent

    def _chart_card(self, grid: QGridLayout, row: int, column: int, title: str, suffix: str) -> LineChart:
        card = Card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)
        chart = LineChart(y_suffix=suffix, height=150)
        chart.set_empty_text("Waiting for samples…")
        layout.addWidget(chart)
        grid.addWidget(card, row, column)
        return chart

    def _range_changed(self) -> None:
        seconds = int(self.range_combo.currentData() or 300)
        interval = max(1.0, self._timer.interval() / 1000.0)
        points = max(12, int(seconds / interval))
        for chart in (self.cpu_chart, self.ram_chart, self.gpu_chart, self.disk_chart):
            chart.set_max_points(points)

    def refresh(self) -> None:
        self._sample()

    def _sample(self) -> None:
        if not self.isVisible():
            return
        try:
            info = snapshot(self.context.config.workspace_path, include_processes=True)
        except Exception as exc:  # noqa: BLE001 - monitoring must never crash the UI
            self.page_header.set_subtitle(f"Hardware sampling failed: {exc}")
            return
        cpu = info.cpu_percent if info.cpu_percent is not None else 0.0
        self.cpu_card.set_value(
            f"{cpu:.0f}%", f"{info.cpu_cores} cores · {info.cpu_name[:44]}", percent=cpu
        )
        self.ram_card.set_value(
            f"{info.memory.used_mb / 1024:.1f} GB",
            f"of {info.memory.total_mb / 1024:.1f} GB ({info.memory_percent:.0f}%)",
            percent=info.memory_percent,
        )
        self.disk_card.set_value(
            human_size(info.disk_free) + " free",
            f"{info.disk_percent:.0f}% used of {human_size(info.disk_total)}",
            percent=info.disk_percent,
        )
        if info.gpus:
            gpu = info.gpus[0]
            utilization = gpu.utilization_percent or 0
            vram_percent = (
                100.0 * gpu.memory_used_mb / gpu.memory_total_mb
                if gpu.memory_total_mb
                else 0.0
            )
            self.gpu_card.set_value(
                gpu.name,
                f"{gpu.memory_used_mb / 1024:.1f} / {gpu.memory_total_mb / 1024:.1f} GB"
                f" · {utilization}% utilization",
                percent=utilization,
            )
            self.gpu_chart.append("GPU utilization", utilization)
            self.gpu_chart.append("VRAM", vram_percent)
        else:
            self.gpu_card.set_value(
                "No NVIDIA GPU",
                "The local tabular engine trains on CPU. This is expected on laptops.",
                percent=0,
            )
            self.gpu_chart.set_empty_text("No NVIDIA GPU detected")
        self.cpu_chart.append("CPU", cpu)
        self.ram_chart.append("RAM", info.memory_percent)
        self.disk_chart.append("Disk", info.disk_percent)
        set_table_rows(
            self.processes,
            [
                (row.get("name", "?"), str(row.get("pid", "")), f"{row.get('rss_mb', 0):.1f}")
                for row in info.top_processes
            ],
        )
        self.page_header.set_subtitle(
            "Live CPU, memory, GPU and storage · "
            f"{info.process_count if info.process_count is not None else '—'} processes"
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._range_changed()
        self._sample()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)
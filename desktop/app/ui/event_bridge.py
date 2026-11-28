"""Marshal thread-safe EventBus messages onto the Qt GUI thread.

Background provider threads publish directly on the EventBus. A Qt object must
never be touched from those threads, so the bridge subscribes to the bus and
re-emits through Qt signals; auto-connections deliver them to the main thread.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from app.core.events import TOPIC_CONFIG, TOPIC_JOB, TOPIC_PROJECT, EventBus


class EventBridge(QObject):
    job_event = pyqtSignal(object)
    project_event = pyqtSignal(object)
    config_event = pyqtSignal(object)

    def __init__(self, bus: EventBus, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._unsubscribers = [
            bus.subscribe(TOPIC_JOB, self.job_event.emit),
            bus.subscribe(TOPIC_PROJECT, self.project_event.emit),
            bus.subscribe(TOPIC_CONFIG, self.config_event.emit),
        ]

    def detach(self) -> None:
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers.clear()
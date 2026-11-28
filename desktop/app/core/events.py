"""Thread-safe in-process event bus.

Background training threads publish here; Qt pages subscribe from the GUI
thread and marshal the payload with a queued signal. Keeping the bus free of
Qt imports is what lets the execution layer be unit-tested without a display.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from typing import Any, Callable

Callback = Callable[[dict[str, Any]], None]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callback]] = defaultdict(list)
        self._lock = threading.RLock()
        self._logger = logging.getLogger("furina.events")

    def subscribe(self, topic: str, callback: Callback) -> Callable[[], None]:
        with self._lock:
            self._subscribers[topic].append(callback)

        def unsubscribe() -> None:
            with self._lock:
                try:
                    self._subscribers[topic].remove(callback)
                except ValueError:
                    pass

        return unsubscribe

    def publish(self, topic: str, payload: dict[str, Any] | None = None) -> None:
        message = dict(payload or {})
        with self._lock:
            subscribers = list(self._subscribers.get(topic, ()))
            wildcard = list(self._subscribers.get("*", ()))
        for callback in subscribers + wildcard:
            try:
                callback(message)
            except Exception:  # noqa: BLE001 - one bad listener must not break a job
                self._logger.exception("Event subscriber failed for topic %s", topic)

    def clear(self) -> None:
        with self._lock:
            self._subscribers.clear()


#: Well-known topics. Using constants avoids typo-silent subscriptions.
TOPIC_LOG = "job.log"
TOPIC_JOB = "job.updated"
TOPIC_PROJECT = "project.changed"
TOPIC_DATASET = "dataset.changed"
TOPIC_CONFIG = "config.changed"
TOPIC_SERVER = "server.changed"
TOPIC_NOTIFY = "notify"
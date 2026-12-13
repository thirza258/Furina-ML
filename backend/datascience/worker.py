"""Background poller for Data Science jobs.

Same contract as the lifecycle worker: atomic claim, cooperative cancellation
and a daemon thread that refuses to start under management commands. A Redis
queue can replace :func:`poll_once` without changing the job service.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from django.db import close_old_connections, transaction

logger = logging.getLogger(__name__)

_poller_thread: threading.Thread | None = None
_stop_event = threading.Event()
IDLE_SECONDS = 2.0
STALE_JOB_SECONDS = 1800


def start_poller() -> bool:
    global _poller_thread
    if _poller_thread is not None and _poller_thread.is_alive():
        return False
    _stop_event.clear()
    _poller_thread = threading.Thread(target=_loop, name="furina-datascience-poller", daemon=True)
    _poller_thread.start()
    logger.info("Data Science job poller started.")
    return True


def stop_poller() -> None:  # pragma: no cover - shutdown path
    _stop_event.set()
    if _poller_thread is not None:
        _poller_thread.join(timeout=10)


def _loop() -> None:
    while not _stop_event.is_set():
        try:
            job = poll_once()
            if job is not None:
                from datascience.services.jobs import execute_job

                execute_job(job)
        except Exception:  # noqa: BLE001 - the poller must survive a bad job
            logger.exception("Data Science poll loop failed; retrying.")
        finally:
            close_old_connections()
        _stop_event.wait(IDLE_SECONDS)


def poll_once() -> Any:
    from datascience.models import DataScienceJob

    return claim_next_job(DataScienceJob)


def claim_next_job(model: Any) -> Any:
    with transaction.atomic():
        candidate = (
            model.objects.select_for_update(skip_locked=True)
            .filter(status="queued")
            .order_by("created_at")
            .first()
        )
        if candidate is None:
            return None
        if candidate.cancel_requested:
            candidate.status = "cancelled"
            candidate.save(update_fields=["status"])
            return None
        candidate.status = "running"
        candidate.save(update_fields=["status"])
        return candidate
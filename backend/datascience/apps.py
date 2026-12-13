from django.apps import AppConfig


class DataScienceConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "datascience"
    verbose_name = "Data Science Studio"

    def ready(self) -> None:
        """Start the Data Science job poller under a real server only.

        Analysis work is small next to model training, but report generation
        and large EDA jobs must still leave the HTTP request. The same
        guardrails as the lifecycle poller apply: never under a management
        command, and a deployment may hand the queue to an external runner
        with ``FURINA_DISABLE_JOB_POLLER=1``.
        """
        import os
        import sys
        from pathlib import Path

        if os.getenv("FURINA_DISABLE_JOB_POLLER") == "1":
            return
        executable = Path(sys.argv[0]).name
        command = sys.argv[1] if len(sys.argv) > 1 else ""
        if executable in {"gunicorn", "daphne", "uwsgi"}:
            pass  # A real server; its argv carries flags, not a subcommand.
        elif executable in {"manage.py", "django-admin"} or sys.argv[0].endswith("manage.py"):
            if command != "runserver":
                return
        else:
            return
        try:
            from datascience.worker import start_poller

            start_poller()
        except Exception:  # noqa: BLE001 - a poller failure must never stop boot
            import logging

            logging.getLogger(__name__).exception(
                "Data Science job poller failed to start; jobs stay queued."
            )
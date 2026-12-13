"""Job execution for the Data Science Studio.

Jobs are durable rows. The poller in :mod:`datascience.worker` claims one and
calls :func:`execute_job`; a synchronous API path can call the same function
with ``run_now=True``. Keeping one implementation means asynchronous and
synchronous runs produce identical outputs.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from django.db import transaction
from django.utils import timezone

logger = logging.getLogger(__name__)


def enqueue(project, kind: str, payload: dict | None = None, *, user=None):
    from datascience.models import DataScienceJob

    return DataScienceJob.objects.create(
        project=project,
        kind=kind,
        payload=payload or {},
        created_by=user if getattr(user, "is_authenticated", False) else None,
    )


def _version_for(project, version_id):
    from datascience.models import DatasetVersion

    return DatasetVersion.objects.get(pk=version_id, dataset__project=project)


def _record(project, version, analysis_type, configuration, output, *, user=None, duration_ms=0, warnings=None):
    from datascience.models import AnalysisResult, AnalysisSession

    session = AnalysisSession.objects.create(
        project=project,
        version=version,
        analysis_type=analysis_type,
        configuration=configuration,
        status="completed",
        duration_ms=duration_ms,
        created_by=user if getattr(user, "is_authenticated", False) else None,
        finished_at=timezone.now(),
    )
    AnalysisResult.objects.create(
        session=session,
        output=output,
        metrics={},
        warnings=list(warnings or []),
    )
    return session


def execute_job(job) -> None:
    """Run one claimed job and persist its status and result."""
    from datascience.models import DataScienceJob

    job.status = "running"
    job.started_at = timezone.now()
    job.progress = None
    job.save(update_fields=["status", "started_at", "progress"])

    if job.cancel_requested:
        job.status = "cancelled"
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at"])
        return

    started = time.monotonic()
    try:
        result = _dispatch(job)
        job.result = result or {}
        job.status = "completed"
        if job.cancel_requested:
            job.status = "cancelled"
        job.progress = None
    except Exception as exc:  # noqa: BLE001 - the job row carries the failure
        logger.exception("Data Science job %s failed", job.pk)
        job.status = "failed"
        job.error = _clean_error(exc)
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "error", "finished_at"])
        return
    job.finished_at = timezone.now()
    job.save(update_fields=["status", "result", "progress", "finished_at"])
    logger.info("Data Science job %s completed in %.0f ms", job.pk, (time.monotonic() - started) * 1000)


def _clean_error(exc: Exception) -> str:
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return str(exc)[:2000]
    return f"{type(exc).__name__}: {exc}"[:2000]


def _dispatch(job) -> dict:
    from datascience.models import DataScienceExperiment, VisualizationArtifact
    from datascience.services.correlation import correlation_matrix
    from datascience.services.descriptive import describe_dataframe
    from datascience.services.distributions import evaluate as evaluate_distribution
    from datascience.services.eda import run_eda
    from datascience.services.hypothesis import run_hypothesis_test
    from datascience.services.ingest import write_version
    from datascience.services.pipeline import execute_and_save
    from datascience.services.profiling import build_profile
    from datascience.services.reporting import auto_compose, export_report
    from datascience.services.visualization import build_chart

    project = job.project
    payload = dict(job.payload or {})
    version_id = payload.get("version")
    version = _version_for(project, version_id) if version_id else None
    kind = job.kind

    if kind == "profile":
        if version is None:
            raise ValueError("A dataset version is required.")
        frame = version.load_dataframe()
        profile = build_profile(frame)
        if hasattr(version, "profile"):
            cached = version.profile
            cached.column_statistics = profile["column_statistics"]
            cached.numeric_summary = profile["numeric_summary"]
            cached.categorical_summary = profile["categorical_summary"]
            cached.quality_report = profile["quality_report"]
            cached.sampled_rows = profile["sampled_rows"]
            cached.save()
        else:
            from datascience.models import DataProfile

            DataProfile.objects.create(
                version=version,
                column_statistics=profile["column_statistics"],
                numeric_summary=profile["numeric_summary"],
                categorical_summary=profile["categorical_summary"],
                quality_report=profile["quality_report"],
                sampled_rows=profile["sampled_rows"],
            )
        return {"version": str(version.pk), "quality": profile["quality_report"]["summary"]}

    if kind == "eda":
        if version is None:
            raise ValueError("A dataset version is required.")
        started = time.monotonic()
        output = run_eda(
            version.load_dataframe(),
            columns=payload.get("columns"),
            group_column=payload.get("group_column"),
            seed=int(payload.get("seed") or 0),
        )
        session = _record(
            project,
            version,
            "eda",
            payload,
            output,
            user=job.created_by,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return {"session": str(session.pk), "output": output}

    if kind in {"statistics", "hypothesis", "correlation"}:
        if version is None:
            raise ValueError("A dataset version is required.")
        frame = version.load_dataframe()
        started = time.monotonic()
        if kind == "correlation":
            output = correlation_matrix(
                frame,
                columns=payload.get("columns"),
                method=payload.get("method", "pearson"),
                alpha=float(payload.get("alpha") or 0.05),
                correction=payload.get("correction", "holm"),
            )
            analysis_type = "correlation"
        elif kind == "hypothesis":
            test_type = payload.get("test_type")
            if not test_type:
                raise ValueError("A test type is required.")
            output = run_hypothesis_test(test_type, frame, payload.get("parameters") or {})
            from datascience.models import StatisticalTestRun

            StatisticalTestRun.objects.create(
                version=version,
                test_type=test_type,
                parameters=payload.get("parameters") or {},
                results=output,
                created_by=job.created_by,
            )
            analysis_type = "hypothesis_test"
        else:
            analysis_kind = payload.get("analysis") or "descriptive"
            if analysis_kind == "descriptive":
                output = describe_dataframe(
                    frame,
                    columns=payload.get("columns"),
                    percentiles=payload.get("percentiles") or (1, 5, 10, 25, 50, 75, 90, 95, 99),
                )
                analysis_type = "descriptive"
            elif analysis_kind == "distribution":
                output = evaluate_distribution(
                    payload.get("distribution"),
                    parameters=payload.get("parameters"),
                    action=payload.get("action", "plot"),
                    points=payload.get("points"),
                    probability=payload.get("probability"),
                    sample_size=int(payload.get("sample_size") or 1000),
                    seed=payload.get("seed"),
                    data=payload.get("data"),
                )
                analysis_type = "distribution"
            else:
                raise ValueError("Unknown statistics analysis kind.")
        session = _record(
            project,
            version,
            analysis_type,
            payload,
            output,
            user=job.created_by,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return {"session": str(session.pk), "output": output}

    if kind == "transformation":
        if version is None:
            raise ValueError("A source version is required.")
        steps = payload.get("steps") or []
        dataset = version.dataset
        output_version, preview = execute_and_save(
            version,
            steps,
            dataset=dataset,
            loader=lambda version_id: _version_for(project, version_id).load_dataframe(),
            user=job.created_by,
            notes=payload.get("notes") or "",
        )
        started = time.monotonic()
        session = _record(
            project,
            version,
            "transformation",
            {"steps": steps},
            preview,
            user=job.created_by,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        session.output_version = output_version
        session.save(update_fields=["output_version"])
        return {
            "session": str(session.pk),
            "output_version": str(output_version.pk),
            "preview": preview,
        }

    if kind == "visualization":
        if version is None:
            raise ValueError("A dataset version is required.")
        output = build_chart(version.load_dataframe(), payload.get("chart_type"), payload.get("configuration") or {})
        artifact = VisualizationArtifact.objects.create(
            project=project,
            version=version,
            title=output["title"],
            chart_type=payload.get("chart_type"),
            configuration=payload.get("configuration") or {},
            data=output["data"],
            notes="\n".join(output.get("notes") or []),
            created_by=job.created_by,
        )
        return {"artifact": str(artifact.pk), "chart": output}

    if kind == "report":
        if version is None:
            raise ValueError("A dataset version is required.")
        composed = auto_compose(project, version=version, include=payload.get("include"))
        composed["content"]["metadata"]["job"] = str(job.pk)
        export_format = payload.get("export_format") or "html"
        data, media_type, extension = export_report(composed["title"], composed["content"], export_format)
        from django.core.files.base import ContentFile
        from datascience.models import DataScienceReport

        report = DataScienceReport.objects.create(
            project=project,
            title=composed["title"],
            content=composed["content"],
            export_format=export_format,
            references=composed["content"].get("references") or {},
            created_by=job.created_by,
        )
        report.export_file.save(f"report-{report.pk}.{extension}", ContentFile(data), save=True)
        return {"report": str(report.pk), "download": report.export_file.url}

    raise ValueError(f"Unknown job kind '{kind}'.")


def run_now(job) -> Any:
    """Execute a job synchronously. Used by tests and by opt-in API calls."""
    with transaction.atomic():
        execute_job(job)
        job.refresh_from_db()
    return job
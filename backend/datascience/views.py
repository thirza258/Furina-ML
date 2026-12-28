"""HTTP API for the Data Science Studio.

All endpoints are mounted under ``/api/datascience/``. Anonymous visitors can
use the Studio: their projects are scoped to the Django session. Signed-in
users see only their own projects. Every version lookup goes through the same
ownership scoping, so a guessed UUID never crosses accounts.

Long-running work can be queued by adding ``"async": true`` to the request; the
response then contains a job id. The same services run synchronously when a
request omits it, which keeps small analyses immediate.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import time
from pathlib import Path

import pandas as pd
from typing import Any

from django.conf import settings
from django.core.files.base import ContentFile
from django.db.models import Q
from django.http import FileResponse, HttpResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.serializers import Serializer
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.generics import GenericAPIView

from core.ml.io import DataError, json_safe
from core.ownership import ownership_for
from datascience import serializers
from datascience.models import (
    ANALYSIS_STATUSES,
    AnalysisResult,
    AnalysisSession,
    DataProfile,
    DataScienceDataset,
    DataScienceExperiment,
    DataScienceJob,
    DataScienceProject,
    DataScienceReport,
    DatasetVersion,
    NotebookArtifact,
    StatisticalTestRun,
    TransformationPipeline,
    VisualizationArtifact,
    ensure_session_key,
)
from datascience.services import ingest
from datascience.services.assistant import AssistantUnavailable, is_configured as assistant_configured
from datascience.services.assistant import ask as ask_assistant
from datascience.services.correlation import (
    CorrelationError,
    categorical_association,
    correlation_matrix,
    covariance_matrix,
    partial_correlation,
    point_biserial,
)
from datascience.services.descriptive import describe_dataframe
from datascience.services.distributions import (
    DistributionError,
    available_distributions,
    evaluate as evaluate_distribution,
)
from datascience.services.eda import EDAError, run_eda
from datascience.services.hypothesis import (
    StatisticsError,
    adjust_pvalues,
    assumptions_diagnostics,
    power_analysis,
    run_hypothesis_test,
    test_catalogue,
)
from datascience.services.jobs import enqueue, run_now
from datascience.services.profiling import build_profile
from datascience.services.python_lab import (
    PythonLabError,
    available_sandbox,
    empty_notebook,
    execute_python,
    notebook_code,
)
from datascience.services.reporting import ReportError, auto_compose, export_report
from datascience.services.visualization import (
    VisualizationError,
    build_chart,
    render_png,
    render_svg,
)
from datascience.templates_data import PROJECT_TEMPLATES, template_by_slug

SERVICE_ERRORS = (
    DataError,
    EDAError,
    StatisticsError,
    CorrelationError,
    DistributionError,
    ReportError,
    VisualizationError,
    PythonLabError,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _bad(detail: str, code: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"detail": detail}, status=code)


class DataScienceAPIView(GenericAPIView):
    """Base view that gives drf-spectacular a serializer to document.

    The Studio's responses are rich JSON assembled by services rather than
    model serializers, so the generated schema uses a generic object. That is
    less precise than a hand-written schema but every endpoint appears in
    ``/api/docs/`` instead of being silently dropped.
    """

    serializer_class = Serializer


def _scoped_projects(request):
    return DataScienceProject.objects.visible_to(request)


def _project(request, pk) -> DataScienceProject:
    return get_object_or_404(_scoped_projects(request), pk=pk)


def _version(request, pk) -> DatasetVersion:
    return get_object_or_404(DatasetVersion.objects.for_request(request), pk=pk)


def _dataset(request, pk) -> DataScienceDataset:
    return get_object_or_404(
        DataScienceDataset.objects.filter(
            Q(project__owner=request.user)
            if request.user.is_authenticated
            else Q(project__owner__isnull=True, project__session_key=ensure_session_key(request))
        ),
        pk=pk,
    )


def _project_for_version(version: DatasetVersion) -> DataScienceProject:
    return version.dataset.project


def _download_url(request, file_field) -> str | None:
    if not file_field:
        return None
    try:
        return request.build_absolute_uri(file_field.url)
    except (ValueError, NotImplementedError):
        return None


def _delete_version_storage(version) -> None:
    """Delete a version's file unless its bytes are shared with another record.

    A version opened from the workbench references the workbench dataset's
    stored CSV. Deleting the Studio dataset must not delete the workbench file
    underneath it, so shared versions are removed from the database only.
    """
    if version.source_type == "shared":
        return
    if version.dataset_id and version.dataset.core_dataset_id:
        return
    if version.file:
        try:
            from core.models import Dataset as CoreDataset

            if CoreDataset.objects.filter(file=version.file.name).exists():
                # A workbench dataset was created from this version; its file
                # must survive the Studio record.
                return
        except Exception:  # noqa: BLE001 - the check is best-effort; never block deletion
            pass
        version.file.delete(save=False)


def _duration(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _record_session(
    project,
    version,
    analysis_type,
    configuration,
    output,
    *,
    user=None,
    duration_ms=0,
    warnings=None,
) -> AnalysisSession:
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
        session=session, output=output, metrics={}, warnings=list(warnings or [])
    )
    return session


def _async_requested(request) -> bool:
    value = request.data.get("async") if isinstance(request.data, dict) else None
    return bool(value) and str(value).lower() not in {"0", "false", "no"}


def _enqueue_or_none(request, project, kind, payload) -> Response | None:
    if not _async_requested(request):
        return None
    job = enqueue(project, kind, payload, user=request.user)
    return Response(
        {"detail": "Analysis queued.", "job": serializers.DataScienceJobSerializer(job).data},
        status=status.HTTP_202_ACCEPTED,
    )


def _service_error(exc: Exception) -> Response:
    return _bad(str(exc))


# --------------------------------------------------------------------------- #
# Projects
# --------------------------------------------------------------------------- #
class ProjectListCreateView(DataScienceAPIView):
    @extend_schema(responses=dict)
    def get(self, request):
        query = _scoped_projects(request)
        search = str(request.query_params.get("q") or "").strip()
        if search:
            query = query.filter(
                Q(name__icontains=search)
                | Q(description__icontains=search)
                | Q(research_question__icontains=search)
            )
        archived = request.query_params.get("archived")
        query = query.filter(archived=str(archived).lower() in {"1", "true", "yes"}) if archived is not None else query
        return Response(
            {
                "results": serializers.DataScienceProjectSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    @extend_schema(request=serializers.ProjectCreateSerializer, responses=dict)
    def post(self, request):
        serializer = serializers.ProjectCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        template = template_by_slug(data["template_slug"])
        project = DataScienceProject.objects.create(
            owner=request.user if request.user.is_authenticated else None,
            session_key="" if request.user.is_authenticated else ensure_session_key(request),
            name=data["name"],
            description=data["description"] or (template["description"] if template else ""),
            research_question=data["research_question"] or (template["research_question"] if template else ""),
            template_slug=data["template_slug"],
        )
        if template and template.get("steps"):
            TransformationPipeline.objects.create(
                project=project,
                name=f"{template['name']} starter recipe",
                description="Created from the project template. Review the steps and choose columns before executing.",
                steps=template["steps"],
            )
        return Response(
            {
                "project": serializers.DataScienceProjectSerializer(project).data,
                "template": template,
                "project_templates_endpoint": "/api/datascience/templates/",
            },
            status=status.HTTP_201_CREATED,
        )


class ProjectDetailView(DataScienceAPIView):
    @extend_schema(responses=dict)
    def get(self, request, pk):
        project = _project(request, pk)
        datasets = project.datasets.order_by("-updated_at")[:50]
        analyses = project.analyses.order_by("-created_at")[:20]
        return Response(
            {
                "project": serializers.DataScienceProjectSerializer(project).data,
                "datasets": serializers.DataScienceDatasetSerializer(datasets, many=True).data,
                "recent_analyses": serializers.AnalysisSessionSummarySerializer(analyses, many=True).data,
                "recent_reports": serializers.DataScienceReportSerializer(
                    project.reports.order_by("-updated_at")[:10], many=True
                ).data,
                "recent_experiments": serializers.DataScienceExperimentSerializer(
                    project.experiments.order_by("-created_at")[:10], many=True
                ).data,
                "pipelines": serializers.TransformationPipelineSerializer(
                    project.pipelines.order_by("-updated_at")[:20], many=True
                ).data,
            }
        )

    def patch(self, request, pk):
        project = _project(request, pk)
        serializer = serializers.ProjectUpdateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        for field, value in serializer.validated_data.items():
            setattr(project, field, value)
        project.save()
        return Response(serializers.DataScienceProjectSerializer(project).data)

    def delete(self, request, pk):
        project = _project(request, pk)
        for version in DatasetVersion.objects.filter(dataset__project=project).select_related("dataset"):
            _delete_version_storage(version)
        for chart in project.visualizations.all():
            if chart.export_file:
                chart.export_file.delete(save=False)
        for report in project.reports.all():
            if report.export_file:
                report.export_file.delete(save=False)
        project.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class TemplateListView(DataScienceAPIView):
    def get(self, request):
        return Response({"results": PROJECT_TEMPLATES, "count": len(PROJECT_TEMPLATES)})


class TemplateDetailView(DataScienceAPIView):
    def get(self, request, slug):
        template = template_by_slug(slug)
        if template is None:
            return _bad("That project template does not exist.", status.HTTP_404_NOT_FOUND)
        return Response(template)


# --------------------------------------------------------------------------- #
# Datasets and versions
# --------------------------------------------------------------------------- #
class DatasetListView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = DataScienceDataset.objects.filter(
            project__in=_scoped_projects(request)
        ).select_related("project")
        if project_id:
            query = query.filter(project_id=project_id)
        search = str(request.query_params.get("q") or "").strip()
        if search:
            query = query.filter(name__icontains=search)
        return Response(
            {
                "results": serializers.DataScienceDatasetSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )


class DatasetUploadView(DataScienceAPIView):
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        project_id = request.data.get("project")
        if not project_id:
            return _bad("Choose a project for the dataset.")
        project = _project(request, project_id)
        upload = request.FILES.get("file")
        if upload is None:
            return _bad("Attach a dataset file.")
        if upload.size and upload.size > settings.MAX_UPLOAD_BYTES:
            return _bad(
                f"The file is larger than this server's {settings.MAX_UPLOAD_BYTES / 1_048_576:.0f} MB limit."
            )
        try:
            frame, original_name, source_format, notes = ingest.ingest_upload(
                upload, table=request.data.get("table") or None
            )
        except DataError as exc:
            return _service_error(exc)
        name = str(request.data.get("name") or Path(original_name).stem or "Dataset")[:255]
        dataset = DataScienceDataset.objects.create(
            project=project,
            name=name,
            original_filename=original_name,
            source_format=source_format,
            description=str(request.data.get("description") or "")[:2000],
            created_by=request.user if request.user.is_authenticated else None,
        )
        version = ingest.write_version(
            dataset,
            frame,
            source_type="upload",
            notes="\n".join(notes),
            created_by=request.user if request.user.is_authenticated else None,
        )
        project.touch()
        return Response(
            {
                "dataset": serializers.DataScienceDatasetSerializer(dataset).data,
                "version": serializers.DatasetVersionSerializer(version).data,
            },
            status=status.HTTP_201_CREATED,
        )


class DatasetShareView(DataScienceAPIView):
    """Open a workbench CSV dataset in the Studio without copying its bytes."""

    def post(self, request):
        from core.models import Dataset as CoreDataset

        serializer = serializers.ShareDatasetSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        project = _project(request, data["project"])
        # Only a workbench dataset the requester can see may be shared.
        core_dataset = get_object_or_404(CoreDataset.objects.visible_to(request), pk=data["core_dataset"])
        if not core_dataset.file:
            return _bad("That workbench dataset has no stored file.")
        try:
            frame = core_dataset.load_dataframe()
            path = core_dataset.file.path
            with open(path, "rb") as handle:
                checksum = hashlib.sha256(handle.read()).hexdigest()
        except (OSError, ValueError, DataError) as exc:
            return _service_error(exc if isinstance(exc, DataError) else DataError(str(exc)))
        profile = build_profile(frame)
        dataset = DataScienceDataset.objects.create(
            project=project,
            name=data.get("name") or core_dataset.name,
            original_filename=Path(core_dataset.file.name).name,
            source_format="csv",
            description="Shared by reference from the Traditional ML workbench.",
            core_dataset=core_dataset,
            created_by=request.user if request.user.is_authenticated else None,
        )
        version = DatasetVersion(
            dataset=dataset,
            version=1,
            checksum=checksum,
            row_count=int(frame.shape[0]),
            column_count=int(frame.shape[1]),
            size_bytes=core_dataset.size_bytes,
            schema=profile["column_statistics"],
            source_type="shared",
            notes="Bytes are shared with the workbench dataset; no copy was made.",
            created_by=request.user if request.user.is_authenticated else None,
        )
        version.file.name = core_dataset.file.name
        version.save()
        DataProfile.objects.create(
            version=version,
            column_statistics=profile["column_statistics"],
            numeric_summary=profile["numeric_summary"],
            categorical_summary=profile["categorical_summary"],
            quality_report=profile["quality_report"],
            sampled_rows=profile["sampled_rows"],
        )
        return Response(
            {
                "dataset": serializers.DataScienceDatasetSerializer(dataset).data,
                "version": serializers.DatasetVersionSerializer(version).data,
            },
            status=status.HTTP_201_CREATED,
        )


class DatasetDetailView(DataScienceAPIView):
    def get(self, request, pk):
        dataset = _dataset(request, pk)
        versions = dataset.versions.order_by("-version")
        return Response(
            {
                "dataset": serializers.DataScienceDatasetSerializer(dataset).data,
                "versions": serializers.DatasetVersionSummarySerializer(versions, many=True).data,
            }
        )

    def patch(self, request, pk):
        dataset = _dataset(request, pk)
        serializer = serializers.DatasetRenameSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        dataset.name = serializer.validated_data["name"]
        if "description" in serializer.validated_data:
            dataset.description = serializer.validated_data["description"]
        dataset.save()
        return Response(serializers.DataScienceDatasetSerializer(dataset).data)

    def delete(self, request, pk):
        dataset = _dataset(request, pk)
        for version in dataset.versions.select_related("dataset"):
            _delete_version_storage(version)
        dataset.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class DatasetVersionListView(DataScienceAPIView):
    def get(self, request, pk):
        dataset = _dataset(request, pk)
        versions = dataset.versions.order_by("-version")
        return Response(
            {
                "results": serializers.DatasetVersionSummarySerializer(versions, many=True).data,
                "count": versions.count(),
            }
        )


class VersionDetailView(DataScienceAPIView):
    def get(self, request, pk):
        version = _version(request, pk)
        return Response(serializers.DatasetVersionSerializer(version).data)


class VersionPreviewView(DataScienceAPIView):
    def get(self, request, pk):
        version = _version(request, pk)
        limit = int(request.query_params.get("limit") or 100)
        return Response(ingest.preview_payload(version, limit=min(max(limit, 1), 500)))


class DatasetLatestPreviewView(DataScienceAPIView):
    """PRD convenience route: preview the latest version of a dataset."""

    def get(self, request, pk):
        dataset = _dataset(request, pk)
        version = dataset.latest_version
        if version is None:
            return _bad("That dataset has no versions.", status.HTTP_404_NOT_FOUND)
        limit = int(request.query_params.get("limit") or 100)
        return Response(ingest.preview_payload(version, limit=min(max(limit, 1), 500)))


class DatasetLatestProfileView(DataScienceAPIView):
    """PRD convenience route: profile the latest version of a dataset."""

    def get(self, request, pk):
        dataset = _dataset(request, pk)
        version = dataset.latest_version
        if version is None:
            return _bad("That dataset has no versions.", status.HTTP_404_NOT_FOUND)
        return VersionProfileView().get(request, version.pk)


class VersionProfileView(DataScienceAPIView):
    def get(self, request, pk):
        version = _version(request, pk)
        try:
            profile = version.profile
        except DataProfile.DoesNotExist:
            built = build_profile(version.load_dataframe())
            profile = DataProfile.objects.create(
                version=version,
                column_statistics=built["column_statistics"],
                numeric_summary=built["numeric_summary"],
                categorical_summary=built["categorical_summary"],
                quality_report=built["quality_report"],
                sampled_rows=built["sampled_rows"],
            )
        return Response(serializers.DataProfileSerializer(profile).data)


class VersionDownloadView(DataScienceAPIView):
    def get(self, request, pk):
        version = _version(request, pk)
        if not version.file:
            return _bad("That version has no stored file.", status.HTTP_404_NOT_FOUND)
        filename = f"{version.dataset.name}-v{version.version}.csv".replace("/", "-")
        return FileResponse(
            version.file.open("rb"),
            as_attachment=True,
            filename=filename,
            content_type="text/csv",
        )


class VersionCompareView(DataScienceAPIView):
    def get(self, request):
        first_id = request.query_params.get("a")
        second_id = request.query_params.get("b")
        if not first_id or not second_id:
            return _bad("Provide both a and b version ids.")
        first = _version(request, first_id)
        second = _version(request, second_id)
        if first.dataset_id != second.dataset_id:
            return _bad("Compare two versions of the same dataset.")

        def columns_by_name(version):
            return {str(column.get("name")): column for column in (version.schema or [])}

        left, right = columns_by_name(first), columns_by_name(second)
        added = sorted(set(right) - set(left))
        removed = sorted(set(left) - set(right))
        changed = []
        for name in sorted(set(left) & set(right)):
            before, after = left[name], right[name]
            differences = {
                key: [before.get(key), after.get(key)]
                for key in ("kind", "dtype")
                if before.get(key) != after.get(key)
            }
            if differences:
                changed.append({"column": name, "changes": differences})

        def profile_summary(version):
            try:
                report = version.profile.quality_report or {}
            except DataProfile.DoesNotExist:
                report = {}
            return report.get("summary", {})

        return Response(
            json_safe(
                {
                    "a": serializers.DatasetVersionSummarySerializer(first).data,
                    "b": serializers.DatasetVersionSummarySerializer(second).data,
                    "rows": [first.row_count, second.row_count],
                    "columns": [first.column_count, second.column_count],
                    "schema": {
                        "added": added,
                        "removed": removed,
                        "changed": changed,
                        "same": sorted(set(left) & set(right) - {entry["column"] for entry in changed}),
                    },
                    "quality": [profile_summary(first), profile_summary(second)],
                    "checksums": [first.checksum, second.checksum],
                    "notes": [
                        "A schema change does not by itself mean the analysis should change; inspect the affected columns.",
                    ],
                }
            )
        )


class VersionToWorkbenchView(DataScienceAPIView):
    """Create a workbench Dataset that references this dataset's latest bytes."""

    def post(self, request, pk):
        from core.models import Dataset as CoreDataset
        from core.serializers import DatasetDetailSerializer

        dataset_record = _dataset(request, pk)
        version = dataset_record.latest_version
        if version is None or not version.file:
            return _bad("That dataset has no stored version.")
        dataset = CoreDataset.objects.create(
            **ownership_for(request),
            name=f"{version.dataset.name} v{version.version}",
            source="upload",
            n_rows=version.row_count,
            n_cols=version.column_count,
            columns=version.schema,
            size_bytes=version.size_bytes,
        )
        dataset.file.name = version.file.name
        dataset.save()
        return Response(
            {
                "dataset": DatasetDetailSerializer(dataset, context={"request": request}).data,
                "note": "The workbench dataset references the same stored CSV; no extra copy was made.",
            },
            status=status.HTTP_201_CREATED,
        )


# --------------------------------------------------------------------------- #
# EDA and statistics
# --------------------------------------------------------------------------- #
class EDAView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.EDASerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        project = _project_for_version(version)
        payload = {
            "version": str(version.pk),
            "columns": serializer.validated_data.get("columns"),
            "group_column": serializer.validated_data.get("group_column"),
            "seed": int(request.data.get("seed") or 0),
        }
        queued = _enqueue_or_none(request, project, "eda", payload)
        if queued:
            return queued
        started = time.monotonic()
        try:
            output = run_eda(
                version.load_dataframe(),
                columns=payload["columns"],
                group_column=payload["group_column"],
                seed=payload["seed"],
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        session = _record_session(
            project,
            version,
            "eda",
            payload,
            output,
            user=request.user,
            duration_ms=_duration(started),
        )
        return Response(
            {
                "session": serializers.AnalysisSessionSerializer(session).data,
                "output": output,
            }
        )


class DescriptiveView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.DescriptiveSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        project = _project_for_version(version)
        payload = {
            "version": str(version.pk),
            "columns": serializer.validated_data.get("columns"),
            "percentiles": serializer.validated_data.get("percentiles"),
        }
        queued = _enqueue_or_none(request, project, "statistics", {"analysis": "descriptive", **payload})
        if queued:
            return queued
        started = time.monotonic()
        try:
            output = describe_dataframe(
                version.load_dataframe(),
                columns=payload["columns"],
                percentiles=payload["percentiles"] or (1, 5, 10, 25, 50, 75, 90, 95, 99),
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        session = _record_session(
            project, version, "descriptive", payload, output, user=request.user, duration_ms=_duration(started)
        )
        return Response({"session": serializers.AnalysisSessionSerializer(session).data, "output": output})


class HypothesisTestView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.HypothesisSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        project = _project_for_version(version)
        payload = {
            "version": str(version.pk),
            "test_type": serializer.validated_data["test_type"],
            "parameters": serializer.validated_data.get("parameters") or {},
        }
        queued = _enqueue_or_none(request, project, "hypothesis", payload)
        if queued:
            return queued
        started = time.monotonic()
        try:
            output = run_hypothesis_test(
                payload["test_type"], version.load_dataframe(), payload["parameters"]
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        StatisticalTestRun.objects.create(
            version=version,
            test_type=payload["test_type"],
            parameters=payload["parameters"],
            results=output,
            created_by=request.user if request.user.is_authenticated else None,
        )
        session = _record_session(
            project,
            version,
            "hypothesis_test",
            payload,
            output,
            user=request.user,
            duration_ms=_duration(started),
        )
        return Response({"session": serializers.AnalysisSessionSerializer(session).data, "output": output})


class CorrelationView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.CorrelationSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        project = _project_for_version(version)
        data = serializer.validated_data
        payload = {
            "version": str(version.pk),
            "columns": data.get("columns"),
            "method": data["method"],
            "alpha": data["alpha"],
            "correction": None if data.get("correction") == "none" else data.get("correction"),
        }
        queued = _enqueue_or_none(request, project, "correlation", payload)
        if queued:
            return queued
        started = time.monotonic()
        try:
            output = correlation_matrix(
                version.load_dataframe(),
                columns=payload["columns"],
                method=payload["method"],
                alpha=payload["alpha"],
                correction=payload["correction"],
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        session = _record_session(
            project, version, "correlation", payload, output, user=request.user, duration_ms=_duration(started)
        )
        return Response({"session": serializers.AnalysisSessionSerializer(session).data, "output": output})


class PartialCorrelationView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.PartialCorrelationSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        try:
            output = partial_correlation(
                version.load_dataframe(),
                x=serializer.validated_data["x"],
                y=serializer.validated_data["y"],
                controls=serializer.validated_data["controls"],
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": output})


class CategoricalAssociationView(DataScienceAPIView):
    def post(self, request):
        version = _version(request, request.data.get("version"))
        try:
            output = categorical_association(
                version.load_dataframe(),
                column_a=request.data.get("column_a"),
                column_b=request.data.get("column_b"),
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": output})


class DistributionView(DataScienceAPIView):
    def get(self, request):
        return Response({"results": available_distributions()})

    def post(self, request):
        serializer = serializers.DistributionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        observed = data.get("data")
        if data.get("version"):
            version = _version(request, data["version"])
            column = (data.get("parameters") or {}).get("column") if isinstance(data.get("parameters"), dict) else None
            if not observed and column:
                frame = version.load_dataframe()
                if column not in frame.columns:
                    return _bad(f"Column '{column}' was not found.")
                observed = frame[column].dropna().head(100_000).tolist()
        try:
            output = evaluate_distribution(
                data["distribution"],
                parameters=data.get("parameters"),
                action=data["action"],
                points=data.get("points"),
                probability=data.get("probability"),
                sample_size=data["sample_size"],
                seed=data.get("seed"),
                data=observed,
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": output})


class PowerView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.PowerSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            output = power_analysis(None, serializer.validated_data)
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": json_safe(output)})


class AssumptionsView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.AssumptionsSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        try:
            output = assumptions_diagnostics(version.load_dataframe(), serializer.validated_data)
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": output})


class MultipleTestingView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.MultipleTestingSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            output = adjust_pvalues(
                serializer.validated_data["p_values"], serializer.validated_data["method"]
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"results": output})


class StatisticsView(DataScienceAPIView):
    """One dispatch endpoint matching the PRD's ``POST /statistics/`` shape."""

    def post(self, request):
        kind = str(request.data.get("kind") or "descriptive")
        mapping = {
            "descriptive": DescriptiveView,
            "distribution": DistributionView,
            "hypothesis_test": HypothesisTestView,
            "hypothesis": HypothesisTestView,
            "correlation": CorrelationView,
            "partial_correlation": PartialCorrelationView,
            "categorical_association": CategoricalAssociationView,
            "power": PowerView,
            "assumptions": AssumptionsView,
            "multiple_testing": MultipleTestingView,
        }
        view = mapping.get(kind)
        if view is None:
            return _bad(
                "kind must be one of: " + ", ".join(sorted(mapping.keys())) + "."
            )
        return view().post(request)


class TestCatalogueView(DataScienceAPIView):
    def get(self, request):
        return Response(
            {
                "results": test_catalogue(),
                "notes": [
                    "Choose by design and outcome type before looking at the data.",
                    "Parametric tests assume normality and often equal variance; non-parametric alternatives relax those assumptions.",
                ],
            }
        )


# --------------------------------------------------------------------------- #
# Transformations
# --------------------------------------------------------------------------- #
class TransformationPreviewView(DataScienceAPIView):
    def post(self, request):
        serializer = serializers.TransformationPreviewSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        version = _version(request, serializer.validated_data["version"])
        project = _project_for_version(version)
        from datascience.services.pipeline import execute

        try:
            payload, _frame = execute(
                version,
                serializer.validated_data["steps"],
                loader=lambda version_id: _version(request, version_id).load_dataframe(),
                preview=True,
                limit=serializer.validated_data["limit"],
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"output": payload})


class TransformationExecuteView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = AnalysisSession.objects.filter(
            project__in=_scoped_projects(request), analysis_type="transformation"
        ).select_related("result", "output_version")
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.AnalysisSessionSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        serializer = serializers.PipelineExecuteSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        version = _version(request, data["version"])
        project = _project_for_version(version)
        steps = data.get("steps")
        pipeline = None
        if data.get("pipeline"):
            pipeline = get_object_or_404(TransformationPipeline, pk=data["pipeline"], project=project)
            steps = steps or pipeline.steps
        if not steps:
            return _bad("Provide steps or choose a saved pipeline.")
        payload = {
            "version": str(version.pk),
            "steps": steps,
            "notes": data.get("notes") or "",
            "dataset_name": data.get("dataset_name") or "",
        }
        queued = _enqueue_or_none(request, project, "transformation", payload)
        if queued:
            return queued
        from datascience.services.pipeline import execute_and_save

        started = time.monotonic()
        try:
            output_version, preview = execute_and_save(
                version,
                steps,
                dataset=version.dataset,
                pipeline=pipeline,
                loader=lambda version_id: _version(request, version_id).load_dataframe(),
                user=request.user,
                notes=data.get("notes") or "",
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        session = _record_session(
            project,
            version,
            "transformation",
            {"steps": steps, "pipeline": str(pipeline.pk) if pipeline else None},
            preview,
            user=request.user,
            duration_ms=_duration(started),
        )
        session.output_version = output_version
        session.pipeline = pipeline
        session.save(update_fields=["output_version", "pipeline"])
        return Response(
            {
                "session": serializers.AnalysisSessionSerializer(session).data,
                "output_version": serializers.DatasetVersionSerializer(output_version).data,
                "preview": preview,
            },
            status=status.HTTP_201_CREATED,
        )


class PipelineListCreateView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = TransformationPipeline.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.TransformationPipelineSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        project = _project(request, request.data.get("project"))
        serializer = serializers.TransformationPipelineSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        pipeline = serializer.save(project=project)
        return Response(
            serializers.TransformationPipelineSerializer(pipeline).data,
            status=status.HTTP_201_CREATED,
        )


class PipelineDetailView(DataScienceAPIView):
    def get_object(self, request, pk):
        return get_object_or_404(
            TransformationPipeline.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )

    def get(self, request, pk):
        pipeline = self.get_object(request, pk)
        return Response(serializers.TransformationPipelineSerializer(pipeline).data)

    def patch(self, request, pk):
        pipeline = self.get_object(request, pk)
        if "steps" in request.data:
            pipeline.steps = request.data["steps"]
            pipeline.version += 1
        if "name" in request.data:
            pipeline.name = str(request.data["name"])[:255]
        if "description" in request.data:
            pipeline.description = str(request.data["description"])
        pipeline.save()
        return Response(serializers.TransformationPipelineSerializer(pipeline).data)

    def delete(self, request, pk):
        self.get_object(request, pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class OperationCatalogueView(DataScienceAPIView):
    def get(self, request):
        from datascience.services.wrangling import operation_catalogue

        return Response({"results": operation_catalogue()})


# --------------------------------------------------------------------------- #
# Visualizations
# --------------------------------------------------------------------------- #
class VisualizationListCreateView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = VisualizationArtifact.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.VisualizationArtifactSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        serializer = serializers.VisualizationCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        project = _project(request, data["project"])
        version = get_object_or_404(DatasetVersion, pk=data["version"], dataset__project=project)
        try:
            output = build_chart(version.load_dataframe(), data["chart_type"], data["configuration"])
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        artifact = None
        if data.get("save", True):
            artifact = VisualizationArtifact.objects.create(
                project=project,
                version=version,
                title=data.get("title") or output["title"],
                chart_type=data["chart_type"],
                configuration=data["configuration"],
                data=output["data"],
                notes="\n".join(output.get("notes") or []),
                created_by=request.user if request.user.is_authenticated else None,
            )
        return Response(
            {
                "chart": output,
                "artifact": serializers.VisualizationArtifactSerializer(artifact).data if artifact else None,
            },
            status=status.HTTP_201_CREATED if artifact else status.HTTP_200_OK,
        )


class VisualizationDetailView(DataScienceAPIView):
    def get_object(self, request, pk):
        return get_object_or_404(
            VisualizationArtifact.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )

    def get(self, request, pk):
        artifact = self.get_object(request, pk)
        return Response(serializers.VisualizationArtifactSerializer(artifact).data)

    def delete(self, request, pk):
        artifact = self.get_object(request, pk)
        if artifact.export_file:
            artifact.export_file.delete(save=False)
        artifact.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class VisualizationExportView(DataScienceAPIView):
    def get(self, request, pk):
        artifact = get_object_or_404(
            VisualizationArtifact.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )
        export_format = str(request.query_params.get("format") or "svg").lower()
        chart = {
            "chart_type": artifact.chart_type,
            "title": artifact.title,
            "data": artifact.data,
            "configuration": artifact.configuration,
        }
        try:
            if export_format == "svg":
                payload, media_type, extension = render_svg(chart), "image/svg+xml", "svg"
            elif export_format == "png":
                payload, media_type, extension = render_png(chart), "image/png", "png"
            elif export_format == "html":
                import html as html_module
                import json as json_module

                page = (
                    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                    f"<title>{html_module.escape(artifact.title)}</title>"
                    "<style>body{font:16px/1.6 Georgia,serif;background:#FAF9F6;color:#1A1815;"
                    "max-width:64rem;margin:2rem auto;padding:0 1rem}pre{background:#fff;"
                    "border:1px solid #D8D3C7;padding:1rem;overflow:auto}</style></head><body>"
                    f"<h1>{html_module.escape(artifact.title)}</h1>"
                    "<p>This export contains the chart's data and configuration. "
                    "Open the Visualization Studio for the interactive rendering.</p>"
                    f"<pre>{html_module.escape(json_module.dumps(chart, indent=2, ensure_ascii=False))}</pre>"
                    "</body></html>"
                )
                payload, media_type, extension = page.encode("utf-8"), "text/html", "html"
            else:
                return _bad("format must be svg, png or html.")
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        artifact.export_file.save(
            f"chart-{artifact.pk}.{extension}", ContentFile(payload), save=True
        )
        return HttpResponse(payload, content_type=f"{media_type}; charset=utf-8" if media_type.startswith("text/") else media_type)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
class ReportListCreateView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = DataScienceReport.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.DataScienceReportSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        serializer = serializers.ReportCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        project = _project(request, data["project"])
        version = None
        if data.get("version"):
            version = get_object_or_404(DatasetVersion, pk=data["version"], dataset__project=project)
        if data.get("content"):
            content = data["content"]
            title = data.get("title") or content.get("title") or f"{project.name} report"
        else:
            try:
                composed = auto_compose(
                    project,
                    version=version,
                    analysis_ids=[str(value) for value in data.get("analysis_ids") or []],
                    include=data.get("include"),
                )
            except SERVICE_ERRORS as exc:
                return _service_error(exc)
            content = composed["content"]
            title = data.get("title") or composed["title"]
        report = DataScienceReport.objects.create(
            project=project,
            title=title,
            content=content,
            export_format=data["export_format"],
            references=content.get("references") or {},
            created_by=request.user if request.user.is_authenticated else None,
        )
        try:
            payload, media_type, extension = export_report(title, content, data["export_format"])
        except SERVICE_ERRORS as exc:
            report.delete()
            return _service_error(exc)
        report.export_file.save(f"report-{report.pk}.{extension}", ContentFile(payload), save=True)
        result = serializers.DataScienceReportSerializer(report).data
        result["download_url"] = _download_url(request, report.export_file)
        return Response(result, status=status.HTTP_201_CREATED)


class ReportDetailView(DataScienceAPIView):
    def get_object(self, request, pk):
        return get_object_or_404(
            DataScienceReport.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )

    def get(self, request, pk):
        report = self.get_object(request, pk)
        data = serializers.DataScienceReportSerializer(report).data
        data["download_url"] = _download_url(request, report.export_file)
        return Response(data)

    def patch(self, request, pk):
        report = self.get_object(request, pk)
        serializer = serializers.ReportUpdateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        if "title" in serializer.validated_data:
            report.title = serializer.validated_data["title"]
        if "content" in serializer.validated_data:
            report.content = serializer.validated_data["content"]
        report.save()
        return Response(serializers.DataScienceReportSerializer(report).data)

    def delete(self, request, pk):
        report = self.get_object(request, pk)
        if report.export_file:
            report.export_file.delete(save=False)
        report.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class ReportExportView(DataScienceAPIView):
    def get(self, request, pk):
        report = self.get_object_or_404(request, pk)
        export_format = str(request.query_params.get("format") or report.export_format or "html").lower()
        try:
            payload, media_type, extension = export_report(report.title, report.content, export_format)
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        report.export_format = export_format
        report.export_file.save(f"report-{report.pk}.{extension}", ContentFile(payload), save=True)
        response = HttpResponse(payload, content_type=media_type)
        response["Content-Disposition"] = f'attachment; filename="report-{report.pk}.{extension}"'
        return response

    @staticmethod
    def get_object_or_404(request, pk):
        return get_object_or_404(
            DataScienceReport.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def _library_versions() -> dict:
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _apply_experiment_missing(frame, configuration: dict):
    """Apply the configured missing-value strategy before an experiment runs.

    The comparison table in the PRD is only honest if the strategy was
    actually executed, so the record says what was done and how many rows or
    cells it changed.
    """
    strategy = str(configuration.get("missing_strategy") or "none").lower()
    if strategy in {"", "none", "keep"}:
        return frame, None
    selected = configuration.get("columns") or list(frame.columns)
    selected = [column for column in selected if column in frame.columns]
    if not selected:
        return frame, None
    before_rows = len(frame)
    before_missing = int(frame[selected].isna().sum().sum())
    working = frame.copy()
    group_by = configuration.get("group_by")
    if group_by and group_by not in working.columns:
        group_by = None
    if strategy == "drop":
        working = working.dropna(subset=selected).reset_index(drop=True)
    elif strategy in {"mean", "median", "mode"}:
        for column in selected:
            series = working[column]
            if strategy in {"mean", "median"}:
                numeric = pd.to_numeric(series, errors="coerce")
                if numeric.notna().sum() == 0:
                    continue
                if group_by:
                    fill = numeric.groupby(working[group_by]).transform(strategy)
                else:
                    fill = numeric.agg(strategy)
                working[column] = series.fillna(fill)
            else:
                if group_by:
                    fill = series.groupby(working[group_by]).transform(
                        lambda values: values.fillna(values.mode().iloc[0]) if not values.mode().empty else values
                    )
                else:
                    modes = series.mode(dropna=True)
                    fill = modes.iloc[0] if not modes.empty else None
                if fill is not None:
                    working[column] = series.fillna(fill)
    else:
        return frame, None
    return working, {
        "strategy": strategy,
        "columns": selected,
        "group_by": group_by,
        "rows_before": int(before_rows),
        "rows_after": int(len(working)),
        "missing_cells_before": before_missing,
        "missing_cells_after": int(working[selected].isna().sum().sum()),
    }


def _experiment_summary(output: dict) -> dict:
    if not isinstance(output, dict):
        return {}
    summary = {}
    for key in ("p_value", "statistic", "coefficient", "effect_size", "interpretation", "test_label"):
        if key in output:
            summary[key] = output[key]
    if "result" in output and isinstance(output["result"], dict):
        for key in ("p_value", "statistic", "df", "wilks_lambda"):
            if key in output["result"]:
                summary[key] = output["result"][key]
    for key in ("overview", "summary", "strongest"):
        if key in output:
            summary[key] = output[key]
    return summary


class ExperimentListCreateView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = DataScienceExperiment.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.DataScienceExperimentSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        serializer = serializers.ExperimentCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        project = _project(request, data["project"])
        version = get_object_or_404(DatasetVersion, pk=data["version"], dataset__project=project)
        configuration = dict(data["configuration"])
        configuration["analysis_type"] = data["analysis_type"]
        started = time.monotonic()
        preprocessing = None
        try:
            frame = version.load_dataframe()
            if data["analysis_type"] != "transformation":
                frame, preprocessing = _apply_experiment_missing(frame, configuration)
            if data["analysis_type"] == "descriptive":
                output = describe_dataframe(frame, columns=configuration.get("columns"))
            elif data["analysis_type"] == "eda":
                output = run_eda(frame, columns=configuration.get("columns"))
            elif data["analysis_type"] == "correlation":
                output = correlation_matrix(
                    frame,
                    columns=configuration.get("columns"),
                    method=configuration.get("method", "pearson"),
                )
            elif data["analysis_type"] == "hypothesis_test":
                output = run_hypothesis_test(
                    configuration.get("test_type"),
                    frame,
                    configuration.get("parameters") or {},
                )
            elif data["analysis_type"] == "distribution":
                output = evaluate_distribution(
                    configuration.get("distribution"),
                    parameters=configuration.get("parameters"),
                    action=configuration.get("action", "plot"),
                )
            elif data["analysis_type"] == "transformation":
                from datascience.services.pipeline import execute

                output, _frame = execute(
                    version,
                    configuration.get("steps") or [],
                    loader=lambda version_id: _version(request, version_id).load_dataframe(),
                    preview=True,
                )
            else:  # pragma: no cover - guarded by the serializer
                return _bad("Unknown analysis type.")
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        experiment = DataScienceExperiment.objects.create(
            project=project,
            version=version,
            name=data["name"],
            hypothesis=data["hypothesis"],
            configuration=configuration,
            results={
                "output": output,
                "summary": _experiment_summary(output),
                "preprocessing": preprocessing,
                "duration_ms": _duration(started),
            },
            status="completed",
            seed=data.get("seed"),
            library_versions=_library_versions(),
            created_by=request.user if request.user.is_authenticated else None,
        )
        return Response(
            serializers.DataScienceExperimentSerializer(experiment).data,
            status=status.HTTP_201_CREATED,
        )


class ExperimentCompareView(DataScienceAPIView):
    def get(self, request):
        raw_ids = request.query_params.get("ids") or ""
        ids = [value for value in raw_ids.split(",") if value]
        if not ids:
            return _bad("Provide comma-separated experiment ids in ?ids=.")
        query = DataScienceExperiment.objects.filter(
            project__in=_scoped_projects(request), pk__in=ids
        ).select_related("version")
        experiments = {str(experiment.pk): experiment for experiment in query}
        rows = []
        for experiment_id in ids:
            experiment = experiments.get(str(experiment_id))
            if experiment is None:
                continue
            summary = (experiment.results or {}).get("summary") or {}
            rows.append(
                {
                    "id": str(experiment.pk),
                    "name": experiment.name,
                    "dataset_version": experiment.version.version,
                    "dataset_version_id": str(experiment.version_id),
                    "configuration": experiment.configuration,
                    "results": summary,
                    "seed": experiment.seed,
                    "library_versions": experiment.library_versions,
                    "created_at": experiment.created_at.isoformat(),
                }
            )
        return Response(
            {
                "results": rows,
                "count": len(rows),
                "notes": [
                    "Every value in this comparison was computed by an executed analysis and stored with its configuration.",
                    "Comparing configurations does not make the comparison experimental; confounding still applies.",
                ],
            }
        )


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
class JobListView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = DataScienceJob.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.DataScienceJobSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )


class JobDetailView(DataScienceAPIView):
    def get(self, request, pk):
        job = get_object_or_404(
            DataScienceJob.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )
        return Response(serializers.DataScienceJobSerializer(job).data)


class JobCancelView(DataScienceAPIView):
    def post(self, request, pk):
        job = get_object_or_404(
            DataScienceJob.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )
        if job.is_finished:
            return _bad("That job has already finished.", status.HTTP_409_CONFLICT)
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
            job.finished_at = timezone.now()
        job.save(update_fields=["cancel_requested", "status", "finished_at"])
        return Response(serializers.DataScienceJobSerializer(job).data)


# --------------------------------------------------------------------------- #
# Notebooks and Python Lab
# --------------------------------------------------------------------------- #
class NotebookListCreateView(DataScienceAPIView):
    def get(self, request):
        project_id = request.query_params.get("project")
        query = NotebookArtifact.objects.filter(project__in=_scoped_projects(request))
        if project_id:
            query = query.filter(project_id=project_id)
        return Response(
            {
                "results": serializers.NotebookArtifactSerializer(query[:100], many=True).data,
                "count": query.count(),
            }
        )

    def post(self, request):
        serializer = serializers.NotebookCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        project = _project(request, data["project"])
        notebook = NotebookArtifact.objects.create(
            project=project,
            name=data["name"],
            notebook=data.get("notebook") or empty_notebook(data["name"]),
            notebook_path=data.get("notebook_path") or "",
            created_by=request.user if request.user.is_authenticated else None,
        )
        return Response(
            serializers.NotebookArtifactSerializer(notebook).data,
            status=status.HTTP_201_CREATED,
        )


class NotebookTemplateView(DataScienceAPIView):
    def get(self, request):
        return Response({"notebook": empty_notebook("Untitled analysis")})


class NotebookDetailView(DataScienceAPIView):
    def get_object(self, request, pk):
        return get_object_or_404(
            NotebookArtifact.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )

    def get(self, request, pk):
        return Response(serializers.NotebookArtifactSerializer(self.get_object(request, pk)).data)

    def patch(self, request, pk):
        notebook = self.get_object(request, pk)
        serializer = serializers.NotebookUpdateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        if "name" in serializer.validated_data:
            notebook.name = serializer.validated_data["name"]
        if "notebook" in serializer.validated_data:
            notebook.notebook = serializer.validated_data["notebook"]
        notebook.save()
        return Response(serializers.NotebookArtifactSerializer(notebook).data)

    def delete(self, request, pk):
        self.get_object(request, pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class NotebookExecuteView(DataScienceAPIView):
    def post(self, request, pk):
        notebook = get_object_or_404(
            NotebookArtifact.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )
        serializer = serializers.NotebookExecuteSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        code = notebook_code(notebook.notebook)
        if not code.strip():
            return _bad("That notebook has no executable code cells.")
        dataset_path = None
        if serializer.validated_data.get("version"):
            version = get_object_or_404(
                DatasetVersion,
                pk=serializer.validated_data["version"],
                dataset__project=notebook.project,
            )
            dataset_path = version.file_path()
        try:
            result = execute_python(
                code,
                dataset_path=dataset_path,
                timeout=serializer.validated_data.get("timeout"),
            )
        except SERVICE_ERRORS as exc:
            notebook.execution_status = "failed"
            notebook.save(update_fields=["execution_status"])
            return _service_error(exc)
        notebook.execution_status = result.get("status", "completed")
        notebook.last_result = result
        history = list(notebook.execution_history or [])
        history.append(
            {
                "at": timezone.now().isoformat(),
                "status": result.get("status"),
                "sandbox": result.get("sandbox"),
                "stdout_preview": str(result.get("stdout") or "")[:500],
                "error": str(result.get("error") or "")[:500],
            }
        )
        notebook.execution_history = history[-10:]
        notebook.save(update_fields=["execution_status", "last_result", "execution_history"])
        return Response({"result": result, "notebook": serializers.NotebookArtifactSerializer(notebook).data})


class NotebookDownloadView(DataScienceAPIView):
    def get(self, request, pk):
        notebook = get_object_or_404(
            NotebookArtifact.objects.filter(project__in=_scoped_projects(request)), pk=pk
        )
        import json as json_module

        payload = json_module.dumps(notebook.notebook, ensure_ascii=False, indent=2)
        response = HttpResponse(payload, content_type="application/x-ipynb+json")
        response["Content-Disposition"] = f'attachment; filename="{notebook.pk}.ipynb"'
        return response


class PythonLabRunView(DataScienceAPIView):
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant"

    def get(self, request):
        return Response(
            {
                "sandbox": available_sandbox(),
                "enabled": available_sandbox() != "unavailable",
                "notes": [
                    "Code runs with a restricted import list, no network, resource limits and a wall-clock timeout.",
                    "A dataset version may be exposed read-only as the DataFrame 'df'.",
                ],
            }
        )

    def post(self, request):
        serializer = serializers.PythonLabSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        dataset_path = None
        if serializer.validated_data.get("version"):
            version = _version(request, serializer.validated_data["version"])
            dataset_path = version.file_path()
        try:
            result = execute_python(
                serializer.validated_data["code"],
                dataset_path=dataset_path,
                timeout=serializer.validated_data.get("timeout"),
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        return Response({"result": result})


# --------------------------------------------------------------------------- #
# Assistant
# --------------------------------------------------------------------------- #
class DataScienceAssistantView(DataScienceAPIView):
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant"

    def get(self, request):
        return Response(
            {
                "enabled": assistant_configured(),
                "model": getattr(settings, "OPENROUTER_MODEL", None) if assistant_configured() else None,
                "data_policy": "Only column metadata and executed summary results are sent; no dataset rows.",
            }
        )

    def post(self, request):
        serializer = serializers.AssistantSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        if not assistant_configured():
            return _bad(
                "The Data Science Assistant is not configured on this server. Set OPENROUTER_API_KEY.",
                status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        project = None
        version = None
        analysis = None
        profile = None
        if serializer.validated_data.get("project"):
            project = _project(request, serializer.validated_data["project"])
        if serializer.validated_data.get("version"):
            version = _version(request, serializer.validated_data["version"])
            profile = getattr(version, "profile", None)
        if serializer.validated_data.get("analysis"):
            analysis = get_object_or_404(
                AnalysisSession.objects.filter(project__in=_scoped_projects(request)),
                pk=serializer.validated_data["analysis"],
            )
            if profile is None:
                profile = getattr(analysis.version, "profile", None)
        charts = list(project.visualizations.all()[:10]) if project else []
        try:
            output = ask_assistant(
                serializer.validated_data["messages"],
                profile=profile,
                analysis=analysis,
                charts=charts,
                project=project,
            )
        except SERVICE_ERRORS as exc:
            return _service_error(exc)
        except AssistantUnavailable as exc:
            return _bad(str(exc), status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response(output)


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
class ArtifactDetailView(DataScienceAPIView):
    """Resolve one saved artifact by id.

    A UUID alone does not reveal its table, so ``?kind=visualization|report|
    notebook|version`` selects one. Without ``kind`` the endpoint checks the
    project-scoped artifact tables in order and returns the first match; it
    never returns an artifact the caller does not own.
    """

    def get(self, request, pk):
        kind = str(request.query_params.get("kind") or "").lower()
        project_query = _scoped_projects(request)

        def visualization():
            return VisualizationArtifact.objects.filter(project__in=project_query, pk=pk).first()

        def report():
            return DataScienceReport.objects.filter(project__in=project_query, pk=pk).first()

        def notebook():
            return NotebookArtifact.objects.filter(project__in=project_query, pk=pk).first()

        def version():
            return DatasetVersion.objects.for_request(request).filter(pk=pk).first()

        if kind == "visualization":
            artifact = visualization()
            if artifact is None:
                return _bad("Visualization not found.", status.HTTP_404_NOT_FOUND)
            return Response({"kind": "visualization", "artifact": serializers.VisualizationArtifactSerializer(artifact).data})
        if kind == "report":
            artifact = report()
            if artifact is None:
                return _bad("Report not found.", status.HTTP_404_NOT_FOUND)
            return Response({"kind": "report", "artifact": serializers.DataScienceReportSerializer(artifact).data})
        if kind == "notebook":
            artifact = notebook()
            if artifact is None:
                return _bad("Notebook not found.", status.HTTP_404_NOT_FOUND)
            return Response({"kind": "notebook", "artifact": serializers.NotebookArtifactSerializer(artifact).data})
        if kind == "version":
            artifact = version()
            if artifact is None:
                return _bad("Dataset version not found.", status.HTTP_404_NOT_FOUND)
            return Response({"kind": "version", "artifact": serializers.DatasetVersionSerializer(artifact).data})
        if kind:
            return _bad("kind must be visualization, report, notebook or version.")

        artifact = visualization()
        if artifact is not None:
            return Response({"kind": "visualization", "artifact": serializers.VisualizationArtifactSerializer(artifact).data})
        artifact = report()
        if artifact is not None:
            return Response({"kind": "report", "artifact": serializers.DataScienceReportSerializer(artifact).data})
        artifact = notebook()
        if artifact is not None:
            return Response({"kind": "notebook", "artifact": serializers.NotebookArtifactSerializer(artifact).data})
        artifact = version()
        if artifact is not None:
            return Response({"kind": "version", "artifact": serializers.DatasetVersionSerializer(artifact).data})
        return _bad("Artifact not found.", status.HTTP_404_NOT_FOUND)


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
class DataScienceDashboardView(DataScienceAPIView):
    def get(self, request):
        projects = _scoped_projects(request)
        datasets = DataScienceDataset.objects.filter(project__in=projects)
        return Response(
            {
                "projects": projects.count(),
                "datasets": datasets.count(),
                "versions": DatasetVersion.objects.filter(dataset__in=datasets).count(),
                "analyses": AnalysisSession.objects.filter(project__in=projects).count(),
                "reports": DataScienceReport.objects.filter(project__in=projects).count(),
                "recent_projects": serializers.DataScienceProjectSerializer(projects[:5], many=True).data,
                "recent_datasets": serializers.DataScienceDatasetSerializer(
                    datasets.order_by("-updated_at")[:8], many=True
                ).data,
                "recent_analyses": serializers.AnalysisSessionSummarySerializer(
                    AnalysisSession.objects.filter(project__in=projects).order_by("-created_at")[:8],
                    many=True,
                ).data,
                "capabilities": {
                    "formats": list(ingest.SUPPORTED_EXTENSIONS),
                    "python_lab": available_sandbox(),
                    "assistant": assistant_configured(),
                },
            }
        )
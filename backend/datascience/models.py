"""Persistent models for the Data Science Studio.

The domain is deliberately version-first:

    DataScienceProject -> DataScienceDataset -> DatasetVersion
                                                  |
                    +-----------------------------+------------------+
                    |                             |                  |
               DataProfile                 AnalysisSession   TransformationPipeline
                                                  |                  |
                                            AnalysisResult     AnalysisSession
                                                                     |
                                                              DatasetVersion

Every analysis references an immutable :class:`DatasetVersion`. A
transformation never edits a version; it records a recipe and writes a new
version whose ``parent`` points at its input. That is what makes an old report
keep showing the numbers it was generated from even after the project's data
has moved on.

Large binaries live in ``FileField`` storage, never in PostgreSQL.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

from django.conf import settings
from django.db import models
from django.utils import timezone

# --------------------------------------------------------------------------- #
# Choice sets
# --------------------------------------------------------------------------- #

DATASET_SOURCES = [
    ("upload", "Uploaded file"),
    ("imported", "Imported from a service"),
    ("transformed", "Derived by a transformation"),
    ("shared", "Shared from the ML workbench"),
]

ANALYSIS_TYPES = [
    ("eda", "Exploratory analysis"),
    ("descriptive", "Descriptive statistics"),
    ("distribution", "Probability distribution"),
    ("hypothesis_test", "Hypothesis test"),
    ("correlation", "Correlation analysis"),
    ("transformation", "Transformation"),
    ("visualization", "Visualization"),
    ("report", "Report"),
    ("python", "Python analysis"),
]

ANALYSIS_STATUSES = [
    ("queued", "Queued"),
    ("running", "Running"),
    ("completed", "Completed"),
    ("failed", "Failed"),
    ("cancelled", "Cancelled"),
]

JOB_KINDS = [
    ("profile", "Profile a dataset"),
    ("eda", "Exploratory data analysis"),
    ("statistics", "Statistical analysis"),
    ("hypothesis", "Hypothesis testing"),
    ("correlation", "Correlation analysis"),
    ("transformation", "Dataset transformation"),
    ("visualization", "Chart generation"),
    ("report", "Report generation"),
    ("import", "Dataset import"),
]

JOB_STATUSES = [
    ("queued", "Queued"),
    ("running", "Running"),
    ("completed", "Completed"),
    ("failed", "Failed"),
    ("cancelled", "Cancelled"),
]

REPORT_FORMATS = [
    ("html", "HTML"),
    ("markdown", "Markdown"),
    ("pdf", "PDF"),
    ("docx", "DOCX"),
    ("ipynb", "Jupyter Notebook"),
]

CHART_TYPES = [
    ("bar", "Bar"),
    ("line", "Line"),
    ("area", "Area"),
    ("pie", "Pie"),
    ("donut", "Donut"),
    ("histogram", "Histogram"),
    ("box", "Box plot"),
    ("violin", "Violin plot"),
    ("density", "Density"),
    ("scatter", "Scatter"),
    ("bubble", "Bubble"),
    ("heatmap", "Heatmap"),
    ("ecdf", "ECDF"),
    ("kde", "KDE"),
    ("qq", "Q-Q plot"),
    ("pairplot", "Pair plot"),
    ("parallel", "Parallel coordinates"),
    ("radar", "Radar"),
    ("sankey", "Sankey"),
    ("treemap", "Treemap"),
    ("sunburst", "Sunburst"),
    ("candlestick", "Candlestick"),
    ("seasonal", "Seasonal decomposition"),
    ("geo_point", "Point map"),
    ("geo_density", "Density map"),
    ("network", "Network graph"),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def content_hash_of(payload: bytes) -> str:
    """SHA-256 of raw bytes; a version's identity when a filename is not."""
    return hashlib.sha256(payload).hexdigest()


def ensure_session_key(request) -> str:
    """Return the request's session key, creating the session when needed.

    Anonymous visitors can use the Studio. Their projects are scoped by
    ``session_key`` rather than by a user row, so creating one must not sign
    anybody in or require an account.
    """
    if not request.session.session_key:
        request.session.save()
    return request.session.session_key or ""


class ProjectQueryset(models.QuerySet):
    """A queryset that knows how to scope itself to the caller."""

    def visible_to(self, request) -> "ProjectQueryset":
        user = getattr(request, "user", None)
        if user is not None and user.is_authenticated:
            return self.filter(owner=user)
        return self.filter(owner__isnull=True, session_key=ensure_session_key(request))


class DataScienceProject(models.Model):
    """A container for one analytical investigation."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="datascience_projects",
    )
    #: Set only for anonymous projects. Never exposed in API responses.
    session_key = models.CharField(max_length=64, blank=True, db_index=True)
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default="")
    research_question = models.TextField(blank=True, default="")
    template_slug = models.CharField(max_length=80, blank=True, default="")
    archived = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = ProjectQueryset.as_manager()

    class Meta:
        ordering = ["-updated_at", "-created_at"]
        indexes = [
            models.Index(fields=["owner", "-updated_at"]),
            models.Index(fields=["session_key", "-updated_at"]),
        ]

    def __str__(self) -> str:
        return self.name

    def is_visible_to(self, request) -> bool:
        user = getattr(request, "user", None)
        if user is not None and user.is_authenticated:
            return self.owner_id == user.pk
        return self.owner_id is None and bool(self.session_key) and self.session_key == ensure_session_key(request)

    def touch(self) -> None:
        """Record activity without a full save of every field."""
        DataScienceProject.objects.filter(pk=self.pk).update(updated_at=timezone.now())


class DataScienceDataset(models.Model):
    """A logical dataset inside a project. Its rows live in versions."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="datasets"
    )
    name = models.CharField(max_length=255)
    original_filename = models.CharField(max_length=255, blank=True, default="")
    source_format = models.CharField(max_length=20, default="csv")
    description = models.TextField(blank=True, default="")
    #: A workbench dataset shared by reference, so the bytes are stored once.
    core_dataset = models.ForeignKey(
        "core.Dataset",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_links",
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_datasets",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at", "-created_at"]

    def __str__(self) -> str:
        return self.name

    @property
    def latest_version(self) -> "DatasetVersion | None":
        return self.versions.order_by("-version").first()

    @property
    def version_count(self) -> int:
        return self.versions.count()


class DatasetVersionQuerySet(models.QuerySet):
    def for_request(self, request) -> "DatasetVersionQuerySet":
        user = getattr(request, "user", None)
        if user is not None and user.is_authenticated:
            return self.filter(dataset__project__owner=user)
        return self.filter(
            dataset__project__owner__isnull=True,
            dataset__project__session_key=ensure_session_key(request),
        )


class DatasetVersion(models.Model):
    """An immutable snapshot of a dataset."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(
        DataScienceDataset, on_delete=models.CASCADE, related_name="versions"
    )
    version = models.PositiveSmallIntegerField(default=1)
    parent = models.ForeignKey(
        "self",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="children",
    )
    #: Normalized UTF-8 CSV. Every format is converted once on import, so the
    #: analysis engine has one reader and no per-format branching downstream.
    file = models.FileField(upload_to="datascience/versions/%Y/%m/")
    checksum = models.CharField(max_length=64, db_index=True)
    row_count = models.PositiveIntegerField(default=0)
    column_count = models.PositiveIntegerField(default=0)
    size_bytes = models.PositiveBigIntegerField(default=0)
    schema = models.JSONField(default=list)
    source_type = models.CharField(max_length=20, choices=DATASET_SOURCES, default="upload")
    recipe = models.JSONField(null=True, blank=True)
    notes = models.TextField(blank=True, default="")
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_versions",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    objects = DatasetVersionQuerySet.as_manager()

    class Meta:
        ordering = ["dataset", "-version"]
        constraints = [
            models.UniqueConstraint(
                fields=["dataset", "version"], name="unique_datascience_dataset_version"
            )
        ]
        indexes = [models.Index(fields=["checksum"])]

    def __str__(self) -> str:
        return f"{self.dataset.name} v{self.version}"

    def save(self, *args: Any, **kwargs: Any) -> None:
        """Refuse to rewrite a stored snapshot.

        The only mutable field is ``notes``; a derived dataset gets a new row.
        This is what keeps an analysis result tied to the bytes it saw.
        """
        if not self._state.adding:
            raise ValueError(
                "Dataset versions are immutable. Create a new version instead of editing one."
            )
        super().save(*args, **kwargs)

    def file_path(self) -> str | None:
        try:
            return self.file.path if self.file else None
        except (ValueError, NotImplementedError):
            return None

    def load_dataframe(self) -> Any:
        """Read the normalized CSV back into a DataFrame."""
        from core.ml.io import read_csv

        path = self.file_path()
        if path is not None:
            return read_csv(path, delimiter=",")
        with self.file.open("rb") as handle:
            return read_csv(handle, delimiter=",")

    def load_preview(self, limit: int = 100) -> Any:
        """Read only the first rows. Never materialises the whole file."""
        import pandas as pd

        path = self.file_path()
        if path is not None:
            return pd.read_csv(path, nrows=limit)
        with self.file.open("rb") as handle:
            return pd.read_csv(handle, nrows=limit)

    def column_names(self) -> list[str]:
        return [str(column.get("name")) for column in (self.schema or []) if column.get("name") is not None]


class DataProfile(models.Model):
    """Cached profile and quality report for one immutable version."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    version = models.OneToOneField(
        DatasetVersion, on_delete=models.CASCADE, related_name="profile"
    )
    column_statistics = models.JSONField(default=list)
    numeric_summary = models.JSONField(default=list)
    categorical_summary = models.JSONField(default=list)
    quality_report = models.JSONField(default=dict)
    sampled_rows = models.PositiveIntegerField(default=0)
    computed_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"Profile for {self.version}"


class TransformationPipeline(models.Model):
    """A reusable, ordered recipe of transformation steps."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="pipelines"
    )
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default="")
    steps = models.JSONField(default=list)
    version = models.PositiveSmallIntegerField(default=1)
    is_recipe = models.BooleanField(default=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_pipelines",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return f"{self.name} v{self.version}"


class AnalysisSession(models.Model):
    """One execution of an analysis against one immutable version."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="analyses"
    )
    version = models.ForeignKey(
        DatasetVersion, on_delete=models.CASCADE, related_name="analyses"
    )
    analysis_type = models.CharField(max_length=32, choices=ANALYSIS_TYPES)
    configuration = models.JSONField(default=dict)
    status = models.CharField(max_length=20, choices=ANALYSIS_STATUSES, default="completed")
    error = models.TextField(blank=True, default="")
    #: The version a transformation produced, when this session is a transform.
    output_version = models.ForeignKey(
        DatasetVersion,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="produced_by",
    )
    pipeline = models.ForeignKey(
        TransformationPipeline,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="runs",
    )
    duration_ms = models.PositiveIntegerField(default=0)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_analyses",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["project", "-created_at"])]

    def __str__(self) -> str:
        return f"{self.analysis_type} on {self.version}"


class AnalysisResult(models.Model):
    """The JSON output of an analysis session."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    session = models.OneToOneField(
        AnalysisSession, on_delete=models.CASCADE, related_name="result"
    )
    output = models.JSONField(default=dict)
    metrics = models.JSONField(default=dict)
    warnings = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"Result for {self.session_id}"


class StatisticalTestRun(models.Model):
    """A single hypothesis test, kept so it can be cited in a report."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    version = models.ForeignKey(
        DatasetVersion, on_delete=models.CASCADE, related_name="statistical_tests"
    )
    test_type = models.CharField(max_length=64)
    parameters = models.JSONField(default=dict)
    results = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_tests",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.test_type} on {self.version}"


class VisualizationArtifact(models.Model):
    """A saved chart: its configuration and the data needed to redraw it."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="visualizations"
    )
    version = models.ForeignKey(
        DatasetVersion, on_delete=models.CASCADE, related_name="visualizations"
    )
    title = models.CharField(max_length=255)
    chart_type = models.CharField(max_length=32, choices=CHART_TYPES)
    configuration = models.JSONField(default=dict)
    data = models.JSONField(default=dict)
    notes = models.TextField(blank=True, default="")
    export_file = models.FileField(
        upload_to="datascience/visualizations/%Y/%m/", null=True, blank=True
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_visualizations",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return self.title


class DataScienceExperiment(models.Model):
    """A tracked analysis configuration and its actual result."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="experiments"
    )
    version = models.ForeignKey(
        DatasetVersion, on_delete=models.CASCADE, related_name="experiments"
    )
    name = models.CharField(max_length=255)
    hypothesis = models.TextField(blank=True, default="")
    configuration = models.JSONField(default=dict)
    results = models.JSONField(default=dict)
    status = models.CharField(max_length=20, choices=ANALYSIS_STATUSES, default="completed")
    seed = models.IntegerField(null=True, blank=True)
    library_versions = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_experiments",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return self.name


class DataScienceReport(models.Model):
    """A reproducible analytical report, with references to its inputs."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="reports"
    )
    title = models.CharField(max_length=255)
    content = models.JSONField(default=dict)
    export_format = models.CharField(max_length=20, choices=REPORT_FORMATS, default="html")
    export_file = models.FileField(
        upload_to="datascience/reports/%Y/%m/", null=True, blank=True
    )
    #: The versions, analyses, transforms and charts the report cites.
    references = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_reports",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return self.title


class NotebookArtifact(models.Model):
    """A Python Lab notebook stored in the project."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="notebooks"
    )
    name = models.CharField(max_length=255)
    notebook_path = models.CharField(max_length=255, blank=True, default="")
    notebook = models.JSONField(default=dict)
    execution_status = models.CharField(max_length=20, default="idle")
    #: The most recent sandbox result, and a short history of runs. Kept as
    #: metadata (status, timing, previews), never as an unbounded output store.
    last_result = models.JSONField(default=dict, blank=True)
    execution_history = models.JSONField(default=list, blank=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_notebooks",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return self.name


class DataScienceJob(models.Model):
    """A background execution record.

    ``progress`` is null unless the job can genuinely measure it. A made-up
    percentage is worse than no percentage.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        DataScienceProject, on_delete=models.CASCADE, related_name="jobs"
    )
    kind = models.CharField(max_length=32, choices=JOB_KINDS)
    status = models.CharField(max_length=20, choices=JOB_STATUSES, default="queued")
    progress = models.FloatField(null=True, blank=True)
    payload = models.JSONField(default=dict)
    result = models.JSONField(default=dict)
    error = models.TextField(blank=True, default="")
    cancel_requested = models.BooleanField(default=False)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="datascience_jobs",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "created_at"]),
            models.Index(fields=["project", "-created_at"]),
        ]

    def __str__(self) -> str:
        return f"{self.kind} job {self.id} ({self.status})"

    @property
    def is_finished(self) -> bool:
        return self.status in {"completed", "failed", "cancelled"}
"""Serializers for the Data Science Studio API."""

from __future__ import annotations

from rest_framework import serializers

from datascience.models import (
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
)

MAX_STEPS = 80


class DatasetVersionSummarySerializer(serializers.ModelSerializer):
    class Meta:
        model = DatasetVersion
        fields = [
            "id",
            "version",
            "parent",
            "row_count",
            "column_count",
            "size_bytes",
            "checksum",
            "source_type",
            "notes",
            "created_at",
        ]
        read_only_fields = fields


class DataProfileSerializer(serializers.ModelSerializer):
    class Meta:
        model = DataProfile
        fields = [
            "id",
            "column_statistics",
            "numeric_summary",
            "categorical_summary",
            "quality_report",
            "sampled_rows",
            "computed_at",
        ]
        read_only_fields = fields


class DatasetVersionSerializer(serializers.ModelSerializer):
    profile = DataProfileSerializer(read_only=True)
    dataset_name = serializers.CharField(source="dataset.name", read_only=True)

    class Meta:
        model = DatasetVersion
        fields = [
            "id",
            "dataset",
            "dataset_name",
            "version",
            "parent",
            "row_count",
            "column_count",
            "size_bytes",
            "schema",
            "source_type",
            "recipe",
            "notes",
            "checksum",
            "profile",
            "created_at",
        ]
        read_only_fields = fields


class DataScienceDatasetSerializer(serializers.ModelSerializer):
    latest_version = serializers.SerializerMethodField()
    version_count = serializers.IntegerField(read_only=True)

    class Meta:
        model = DataScienceDataset
        fields = [
            "id",
            "project",
            "name",
            "description",
            "original_filename",
            "source_format",
            "core_dataset",
            "latest_version",
            "version_count",
            "created_at",
            "updated_at",
        ]
        read_only_fields = fields

    def get_latest_version(self, obj):
        version = obj.latest_version
        return DatasetVersionSummarySerializer(version).data if version else None


class DataScienceProjectSerializer(serializers.ModelSerializer):
    dataset_count = serializers.SerializerMethodField()
    analysis_count = serializers.SerializerMethodField()
    report_count = serializers.SerializerMethodField()
    visualization_count = serializers.SerializerMethodField()

    class Meta:
        model = DataScienceProject
        fields = [
            "id",
            "name",
            "description",
            "research_question",
            "template_slug",
            "archived",
            "dataset_count",
            "analysis_count",
            "report_count",
            "visualization_count",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["id", "created_at", "updated_at", "archived"]

    def get_dataset_count(self, obj) -> int:
        return obj.datasets.count()

    def get_analysis_count(self, obj) -> int:
        return obj.analyses.count()

    def get_report_count(self, obj) -> int:
        return obj.reports.count()

    def get_visualization_count(self, obj) -> int:
        return obj.visualizations.count()


class AnalysisResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = AnalysisResult
        fields = ["output", "metrics", "warnings", "created_at"]
        read_only_fields = fields


class AnalysisSessionSerializer(serializers.ModelSerializer):
    result = AnalysisResultSerializer(read_only=True)

    class Meta:
        model = AnalysisSession
        fields = [
            "id",
            "project",
            "version",
            "analysis_type",
            "configuration",
            "status",
            "error",
            "output_version",
            "pipeline",
            "duration_ms",
            "result",
            "created_at",
            "finished_at",
        ]
        read_only_fields = fields


class AnalysisSessionSummarySerializer(serializers.ModelSerializer):
    """A light shape for lists and the dashboard; never includes the output."""

    class Meta:
        model = AnalysisSession
        fields = [
            "id",
            "project",
            "version",
            "analysis_type",
            "status",
            "error",
            "output_version",
            "duration_ms",
            "created_at",
            "finished_at",
        ]
        read_only_fields = fields


class TransformationPipelineSerializer(serializers.ModelSerializer):
    class Meta:
        model = TransformationPipeline
        fields = [
            "id",
            "project",
            "name",
            "description",
            "steps",
            "version",
            "is_recipe",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["id", "project", "version", "created_at", "updated_at"]


class VisualizationArtifactSerializer(serializers.ModelSerializer):
    class Meta:
        model = VisualizationArtifact
        fields = [
            "id",
            "project",
            "version",
            "title",
            "chart_type",
            "configuration",
            "data",
            "notes",
            "export_file",
            "created_at",
        ]
        read_only_fields = ["id", "project", "export_file", "created_at"]


class DataScienceExperimentSerializer(serializers.ModelSerializer):
    class Meta:
        model = DataScienceExperiment
        fields = [
            "id",
            "project",
            "version",
            "name",
            "hypothesis",
            "configuration",
            "results",
            "status",
            "seed",
            "library_versions",
            "created_at",
        ]
        read_only_fields = ["id", "project", "status", "created_at"]


class DataScienceReportSerializer(serializers.ModelSerializer):
    class Meta:
        model = DataScienceReport
        fields = [
            "id",
            "project",
            "title",
            "content",
            "export_format",
            "export_file",
            "references",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["id", "project", "export_file", "created_at", "updated_at"]


class NotebookArtifactSerializer(serializers.ModelSerializer):
    class Meta:
        model = NotebookArtifact
        fields = [
            "id",
            "project",
            "name",
            "notebook_path",
            "notebook",
            "execution_status",
            "last_result",
            "execution_history",
            "created_at",
            "updated_at",
        ]
        read_only_fields = ["id", "project", "execution_status", "created_at", "updated_at"]


class StatisticalTestRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = StatisticalTestRun
        fields = ["id", "version", "test_type", "parameters", "results", "created_at"]
        read_only_fields = fields


class DataScienceJobSerializer(serializers.ModelSerializer):
    class Meta:
        model = DataScienceJob
        fields = [
            "id",
            "project",
            "kind",
            "status",
            "progress",
            "payload",
            "result",
            "error",
            "cancel_requested",
            "created_at",
            "started_at",
            "finished_at",
        ]
        read_only_fields = [
            "id",
            "project",
            "status",
            "progress",
            "result",
            "error",
            "cancel_requested",
            "created_at",
            "started_at",
            "finished_at",
        ]


# --------------------------------------------------------------------------- #
# Input serializers
# --------------------------------------------------------------------------- #
class ProjectCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=255)
    description = serializers.CharField(required=False, allow_blank=True, default="")
    research_question = serializers.CharField(required=False, allow_blank=True, default="")
    template_slug = serializers.CharField(required=False, allow_blank=True, default="", max_length=80)


class ProjectUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=255, required=False)
    description = serializers.CharField(required=False, allow_blank=True)
    research_question = serializers.CharField(required=False, allow_blank=True)
    archived = serializers.BooleanField(required=False)


class DatasetRenameSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=255)
    description = serializers.CharField(required=False, allow_blank=True)


class EDASerializer(serializers.Serializer):
    version = serializers.UUIDField()
    columns = serializers.ListField(child=serializers.CharField(), required=False, allow_empty=False)
    group_column = serializers.CharField(required=False, allow_blank=True, allow_null=True)


class DescriptiveSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    columns = serializers.ListField(child=serializers.CharField(), required=False, allow_empty=False)
    percentiles = serializers.ListField(
        child=serializers.FloatField(min_value=0, max_value=100), required=False
    )


class DistributionSerializer(serializers.Serializer):
    distribution = serializers.CharField(max_length=40)
    action = serializers.ChoiceField(
        choices=["plot", "pdf", "pmf", "cdf", "sf", "ppf", "interval", "sample", "fit", "goodness_of_fit"],
        default="plot",
    )
    parameters = serializers.DictField(required=False, default=dict)
    points = serializers.ListField(child=serializers.FloatField(), required=False)
    probability = serializers.DictField(required=False)
    sample_size = serializers.IntegerField(required=False, min_value=1, max_value=100_000, default=1000)
    seed = serializers.IntegerField(required=False, allow_null=True)
    data = serializers.ListField(child=serializers.FloatField(), required=False)
    version = serializers.UUIDField(required=False)


class HypothesisSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    test_type = serializers.CharField(max_length=40)
    parameters = serializers.DictField(required=False, default=dict)


class CorrelationSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    columns = serializers.ListField(child=serializers.CharField(), required=False)
    method = serializers.ChoiceField(choices=["pearson", "spearman", "kendall"], default="pearson")
    alpha = serializers.FloatField(required=False, min_value=0.0001, max_value=0.9999, default=0.05)
    correction = serializers.ChoiceField(
        choices=["holm", "bonferroni", "fdr_bh", "none"], required=False, default="holm"
    )


class PartialCorrelationSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    x = serializers.CharField()
    y = serializers.CharField()
    controls = serializers.ListField(child=serializers.CharField(), allow_empty=False)
    method = serializers.ChoiceField(choices=["pearson"], default="pearson")


class PowerSerializer(serializers.Serializer):
    design = serializers.ChoiceField(
        choices=["two_sample_t", "one_sample_t", "paired_t", "two_proportion"],
        default="two_sample_t",
    )
    target = serializers.ChoiceField(choices=["power", "sample_size"], default="power")
    effect_size = serializers.FloatField(required=False, default=0.5)
    alpha = serializers.FloatField(required=False, min_value=0.0001, max_value=0.9999, default=0.05)
    power = serializers.FloatField(required=False, min_value=0.0001, max_value=0.9999, default=0.8)
    n = serializers.IntegerField(required=False, min_value=2)
    ratio = serializers.FloatField(required=False, min_value=0.01, default=1.0)
    p1 = serializers.FloatField(required=False, min_value=0.0001, max_value=0.9999)
    p2 = serializers.FloatField(required=False, min_value=0.0001, max_value=0.9999)


class AssumptionsSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    column = serializers.CharField(required=False, allow_blank=True)
    group_column = serializers.CharField(required=False, allow_blank=True)
    value_column = serializers.CharField(required=False, allow_blank=True)


class MultipleTestingSerializer(serializers.Serializer):
    p_values = serializers.ListField(child=serializers.FloatField(min_value=0, max_value=1), allow_empty=False)
    method = serializers.ChoiceField(choices=["holm", "bonferroni", "fdr_bh"], default="holm")


class TransformationPreviewSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    steps = serializers.ListField(child=serializers.DictField(), allow_empty=False)
    limit = serializers.IntegerField(required=False, min_value=1, max_value=500, default=100)


class PipelineExecuteSerializer(serializers.Serializer):
    version = serializers.UUIDField()
    steps = serializers.ListField(child=serializers.DictField(), required=False, allow_empty=False)
    pipeline = serializers.UUIDField(required=False)
    save = serializers.BooleanField(default=False)
    notes = serializers.CharField(required=False, allow_blank=True, default="")
    dataset_name = serializers.CharField(required=False, allow_blank=True, max_length=255)


class VisualizationCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    version = serializers.UUIDField()
    chart_type = serializers.CharField(max_length=32)
    title = serializers.CharField(required=False, allow_blank=True, max_length=255)
    configuration = serializers.DictField(required=False, default=dict)
    save = serializers.BooleanField(default=True)


class ReportCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    title = serializers.CharField(required=False, allow_blank=True, max_length=255)
    version = serializers.UUIDField(required=False)
    analysis_ids = serializers.ListField(child=serializers.UUIDField(), required=False)
    visualization_ids = serializers.ListField(child=serializers.UUIDField(), required=False)
    include = serializers.ListField(child=serializers.CharField(), required=False)
    content = serializers.DictField(required=False)
    export_format = serializers.ChoiceField(
        choices=["html", "markdown", "pdf", "docx", "ipynb"], default="html"
    )


class ReportUpdateSerializer(serializers.Serializer):
    title = serializers.CharField(required=False, max_length=255)
    content = serializers.DictField(required=False)


class ExperimentCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    version = serializers.UUIDField()
    name = serializers.CharField(max_length=255)
    hypothesis = serializers.CharField(required=False, allow_blank=True, default="")
    analysis_type = serializers.ChoiceField(
        choices=["descriptive", "eda", "correlation", "hypothesis_test", "distribution", "transformation"],
        default="descriptive",
    )
    configuration = serializers.DictField(required=False, default=dict)
    seed = serializers.IntegerField(required=False, allow_null=True)


class NotebookCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    name = serializers.CharField(max_length=255)
    notebook = serializers.DictField(required=False)
    notebook_path = serializers.CharField(required=False, allow_blank=True, max_length=255)


class NotebookUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(required=False, max_length=255)
    notebook = serializers.DictField(required=False)


class NotebookExecuteSerializer(serializers.Serializer):
    version = serializers.UUIDField(required=False)
    timeout = serializers.IntegerField(required=False, min_value=1, max_value=120)


class PythonLabSerializer(serializers.Serializer):
    code = serializers.CharField(max_length=100_000)
    version = serializers.UUIDField(required=False)
    timeout = serializers.IntegerField(required=False, min_value=1, max_value=120)


class AssistantSerializer(serializers.Serializer):
    project = serializers.UUIDField(required=False)
    version = serializers.UUIDField(required=False)
    analysis = serializers.UUIDField(required=False)
    messages = serializers.ListField(child=serializers.DictField(), allow_empty=False)


class ShareDatasetSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    core_dataset = serializers.UUIDField()
    name = serializers.CharField(required=False, allow_blank=True, max_length=255)
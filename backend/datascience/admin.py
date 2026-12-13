from django.contrib import admin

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


@admin.register(DataScienceProject)
class DataScienceProjectAdmin(admin.ModelAdmin):
    list_display = ("name", "owner", "template_slug", "archived", "updated_at")
    search_fields = ("name", "description", "research_question")
    list_filter = ("archived", "template_slug")


@admin.register(DataScienceDataset)
class DataScienceDatasetAdmin(admin.ModelAdmin):
    list_display = ("name", "project", "source_format", "created_at")
    search_fields = ("name", "original_filename")


@admin.register(DatasetVersion)
class DatasetVersionAdmin(admin.ModelAdmin):
    list_display = ("dataset", "version", "row_count", "column_count", "source_type", "created_at")
    list_filter = ("source_type",)
    search_fields = ("dataset__name", "checksum")


@admin.register(DataProfile)
class DataProfileAdmin(admin.ModelAdmin):
    list_display = ("version", "sampled_rows", "computed_at")


@admin.register(AnalysisSession)
class AnalysisSessionAdmin(admin.ModelAdmin):
    list_display = ("analysis_type", "project", "version", "status", "duration_ms", "created_at")
    list_filter = ("analysis_type", "status")


@admin.register(AnalysisResult)
class AnalysisResultAdmin(admin.ModelAdmin):
    list_display = ("session", "created_at")


@admin.register(TransformationPipeline)
class TransformationPipelineAdmin(admin.ModelAdmin):
    list_display = ("name", "project", "version", "updated_at")


@admin.register(StatisticalTestRun)
class StatisticalTestRunAdmin(admin.ModelAdmin):
    list_display = ("test_type", "version", "created_at")


@admin.register(VisualizationArtifact)
class VisualizationArtifactAdmin(admin.ModelAdmin):
    list_display = ("title", "chart_type", "project", "created_at")


@admin.register(DataScienceExperiment)
class DataScienceExperimentAdmin(admin.ModelAdmin):
    list_display = ("name", "project", "version", "status", "created_at")


@admin.register(DataScienceReport)
class DataScienceReportAdmin(admin.ModelAdmin):
    list_display = ("title", "project", "export_format", "updated_at")


@admin.register(NotebookArtifact)
class NotebookArtifactAdmin(admin.ModelAdmin):
    list_display = ("name", "project", "execution_status", "updated_at")


@admin.register(DataScienceJob)
class DataScienceJobAdmin(admin.ModelAdmin):
    list_display = ("kind", "project", "status", "created_at", "finished_at")
    list_filter = ("kind", "status")
"""URL routes for the Data Science Studio, mounted under ``/api/datascience/``."""

from django.urls import path

from datascience import academy_views, views

app_name = "datascience"

urlpatterns = [
    # Overview
    path("dashboard/", views.DataScienceDashboardView.as_view(), name="dashboard"),
    path("templates/", views.TemplateListView.as_view(), name="template-list"),
    path("templates/<slug:slug>/", views.TemplateDetailView.as_view(), name="template-detail"),
    # Projects
    path("projects/", views.ProjectListCreateView.as_view(), name="project-list"),
    path("projects/<uuid:pk>/", views.ProjectDetailView.as_view(), name="project-detail"),
    # Datasets and immutable versions
    path("datasets/", views.DatasetListView.as_view(), name="dataset-list"),
    path("datasets/upload/", views.DatasetUploadView.as_view(), name="dataset-upload"),
    path("datasets/share/", views.DatasetShareView.as_view(), name="dataset-share"),
    path("datasets/<uuid:pk>/", views.DatasetDetailView.as_view(), name="dataset-detail"),
    path("datasets/<uuid:pk>/versions/", views.DatasetVersionListView.as_view(), name="dataset-versions"),
    path("datasets/<uuid:pk>/preview/", views.DatasetLatestPreviewView.as_view(), name="dataset-preview"),
    path("datasets/<uuid:pk>/profile/", views.DatasetLatestProfileView.as_view(), name="dataset-profile"),
    path("datasets/<uuid:pk>/to-workbench/", views.VersionToWorkbenchView.as_view(), name="dataset-to-workbench"),
    path("versions/compare/", views.VersionCompareView.as_view(), name="version-compare"),
    path("versions/<uuid:pk>/", views.VersionDetailView.as_view(), name="version-detail"),
    path("versions/<uuid:pk>/preview/", views.VersionPreviewView.as_view(), name="version-preview"),
    path("versions/<uuid:pk>/profile/", views.VersionProfileView.as_view(), name="version-profile"),
    path("versions/<uuid:pk>/download/", views.VersionDownloadView.as_view(), name="version-download"),
    # EDA and statistics
    path("eda/", views.EDAView.as_view(), name="eda"),
    path("statistics/", views.StatisticsView.as_view(), name="statistics"),
    path("descriptive/", views.DescriptiveView.as_view(), name="descriptive"),
    path("distributions/", views.DistributionView.as_view(), name="distributions"),
    path("hypothesis-tests/", views.HypothesisTestView.as_view(), name="hypothesis-tests"),
    path("hypothesis-tests/catalogue/", views.TestCatalogueView.as_view(), name="test-catalogue"),
    path("correlations/", views.CorrelationView.as_view(), name="correlations"),
    path("correlations/partial/", views.PartialCorrelationView.as_view(), name="partial-correlation"),
    path("associations/", views.CategoricalAssociationView.as_view(), name="associations"),
    path("power/", views.PowerView.as_view(), name="power"),
    path("assumptions/", views.AssumptionsView.as_view(), name="assumptions"),
    path("multiple-testing/", views.MultipleTestingView.as_view(), name="multiple-testing"),
    # Wrangling
    path("operations/", views.OperationCatalogueView.as_view(), name="operations"),
    path("transformations/preview/", views.TransformationPreviewView.as_view(), name="transformation-preview"),
    path("transformations/", views.TransformationExecuteView.as_view(), name="transformations"),
    path("pipelines/", views.PipelineListCreateView.as_view(), name="pipeline-list"),
    path("pipelines/<uuid:pk>/", views.PipelineDetailView.as_view(), name="pipeline-detail"),
    # Visualization
    path("visualizations/", views.VisualizationListCreateView.as_view(), name="visualization-list"),
    path("visualizations/<uuid:pk>/", views.VisualizationDetailView.as_view(), name="visualization-detail"),
    path("visualizations/<uuid:pk>/export/", views.VisualizationExportView.as_view(), name="visualization-export"),
    # Reports
    path("reports/", views.ReportListCreateView.as_view(), name="report-list"),
    path("reports/<uuid:pk>/", views.ReportDetailView.as_view(), name="report-detail"),
    path("reports/<uuid:pk>/export/", views.ReportExportView.as_view(), name="report-export"),
    # Experiments
    path("experiments/", views.ExperimentListCreateView.as_view(), name="experiment-list"),
    path("experiments/compare/", views.ExperimentCompareView.as_view(), name="experiment-compare"),
    # Jobs
    path("jobs/", views.JobListView.as_view(), name="job-list"),
    path("jobs/<uuid:pk>/", views.JobDetailView.as_view(), name="job-detail"),
    path("jobs/<uuid:pk>/cancel/", views.JobCancelView.as_view(), name="job-cancel"),
    # Python Lab and notebooks
    path("python-lab/", views.PythonLabRunView.as_view(), name="python-lab"),
    path("notebooks/", views.NotebookListCreateView.as_view(), name="notebook-list"),
    path("notebooks/templates/", views.NotebookTemplateView.as_view(), name="notebook-templates"),
    path("notebooks/<uuid:pk>/", views.NotebookDetailView.as_view(), name="notebook-detail"),
    path("notebooks/<uuid:pk>/execute/", views.NotebookExecuteView.as_view(), name="notebook-execute"),
    path("notebooks/<uuid:pk>/download/", views.NotebookDownloadView.as_view(), name="notebook-download"),
    # Assistant
    path("assistant/", views.DataScienceAssistantView.as_view(), name="assistant"),
    path("artifacts/<uuid:pk>/", views.ArtifactDetailView.as_view(), name="artifact-detail"),
    # Data Science Academy
    path("academy/", academy_views.AcademyCatalogueView.as_view(), name="academy-catalogue"),
    path("academy/courses/", academy_views.AcademyCourseListView.as_view(), name="academy-course-list"),
    path(
        "academy/courses/<str:course_id>/",
        academy_views.AcademyCourseDetailView.as_view(),
        name="academy-course-detail",
    ),
    path(
        "academy/courses/<str:course_id>/lessons/<str:lesson_id>/",
        academy_views.AcademyLessonView.as_view(),
        name="academy-lesson",
    ),
    path(
        "academy/courses/<str:course_id>/exam/",
        academy_views.ExamSubmitView.as_view(),
        name="academy-exam",
    ),
    path(
        "academy/courses/<str:course_id>/submissions/",
        academy_views.CourseSubmissionListCreateView.as_view(),
        name="academy-course-submissions",
    ),
    path("academy/enrollments/", academy_views.EnrollmentListCreateView.as_view(), name="academy-enrollments"),
    path(
        "academy/enrollments/<uuid:pk>/",
        academy_views.EnrollmentDetailView.as_view(),
        name="academy-enrollment-detail",
    ),
    path("academy/progress/", academy_views.AcademyProgressView.as_view(), name="academy-progress"),
    path("academy/submissions/", academy_views.MySubmissionsView.as_view(), name="academy-submissions"),
    path("academy/labs/", academy_views.LabListView.as_view(), name="academy-labs"),
    path("academy/labs/<str:lab_id>/", academy_views.LabDetailView.as_view(), name="academy-lab-detail"),
    path(
        "academy/labs/<str:lab_id>/submissions/",
        academy_views.LabSubmissionView.as_view(),
        name="academy-lab-submissions",
    ),
    path("academy/paths/", academy_views.PathListView.as_view(), name="academy-paths"),
    path(
        "academy/specializations/",
        academy_views.SpecializationListView.as_view(),
        name="academy-specializations",
    ),
    path(
        "academy/certifications/",
        academy_views.CertificationListView.as_view(),
        name="academy-certifications",
    ),
    path(
        "academy/certifications/<str:cert_id>/status/",
        academy_views.CertificationStatusView.as_view(),
        name="academy-certification-status",
    ),
]
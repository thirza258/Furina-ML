"""End-to-end HTTP tests for the Data Science Studio.

These drive the real endpoints through DRF's test client. Uploads and exports
are written to a throwaway MEDIA_ROOT removed after the class.
"""

from __future__ import annotations

import io
import json
import random
import shutil
import tempfile

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from datascience.models import (
    AnalysisSession,
    DataScienceJob,
    DataScienceProject,
    DatasetVersion,
)
from datascience.services.jobs import run_now

MEDIA_ROOT = tempfile.mkdtemp(prefix="furina-datascience-tests-")


def sales_csv(rows: int = 80) -> bytes:
    rng = random.Random(5)
    lines = ["order_id,region,units,revenue,ordered_at"]
    regions = ["north", "south", "east", "west"]
    for index in range(rows):
        region = regions[index % 4]
        units = "" if index % 19 == 0 else str(1 + index % 9)
        revenue = 10.0 + index * 0.7 + (3 if region == "north" else 0) + rng.uniform(-1, 1)
        lines.append(
            f"o-{index:04d},{region},{units},{revenue:.2f},2024-{(index % 12) + 1:02d}-01"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class DataScienceApiTests(TestCase):
    maxDiff = None

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(MEDIA_ROOT, ignore_errors=True)
        super().tearDownClass()

    def setUp(self) -> None:
        self.client = APIClient()
        response = self.client.post(
            "/api/datascience/projects/",
            {"name": "Sales investigation", "research_question": "What differs by region?"},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        self.project = response.json()["project"]
        response = self.client.post(
            "/api/datascience/datasets/upload/",
            {
                "project": self.project["id"],
                "file": SimpleUploadedFile("sales.csv", sales_csv(), content_type="text/csv"),
                "name": "Sales",
            },
            format="multipart",
        )
        self.assertEqual(response.status_code, 201, response.content)
        uploaded = response.json()
        self.dataset = uploaded["dataset"]
        self.version = uploaded["version"]

    def test_dashboard_counts_the_project(self):
        response = self.client.get("/api/datascience/dashboard/")
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertEqual(payload["projects"], 1)
        self.assertEqual(payload["datasets"], 1)
        self.assertIn(".csv", payload["capabilities"]["formats"])

    def test_dataset_profile_and_preview(self):
        response = self.client.get(f"/api/datascience/datasets/{self.dataset['id']}/profile/")
        self.assertEqual(response.status_code, 200, response.content)
        profile = response.json()
        columns = {column["name"]: column for column in profile["column_statistics"]}
        self.assertEqual(columns["units"]["missing"], 5)
        self.assertTrue(columns["order_id"]["possible_identifier"])
        self.assertIn("quality_report", profile)
        preview = self.client.get(
            f"/api/datascience/datasets/{self.dataset['id']}/preview/?limit=5"
        ).json()
        self.assertEqual(preview["returned"], 5)
        self.assertTrue(preview["truncated"])
        self.assertEqual(preview["total_rows"], 80)

    def test_version_download_and_versions_list(self):
        response = self.client.get(f"/api/datascience/datasets/{self.dataset['id']}/versions/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        download = self.client.get(f"/api/datascience/versions/{self.version['id']}/download/")
        self.assertEqual(download.status_code, 200)
        self.assertIn(b"order_id", b"".join(download.streaming_content))

    def test_eda_creates_a_session_with_a_report(self):
        response = self.client.post(
            "/api/datascience/eda/",
            {"version": self.version["id"], "columns": ["units", "revenue", "region"]},
            format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertEqual(payload["session"]["analysis_type"], "eda")
        self.assertEqual(len(payload["output"]["univariate"]), 3)
        self.assertTrue(payload["output"]["report"]["observations"])
        self.assertTrue(payload["output"]["report"]["disclaimer"].lower().find("causation") >= 0)
        self.assertTrue(
            any("causation" in str(note.get("text", "")).lower() for note in payload["output"]["report"]["observations"])
            or "causation" in payload["output"]["report"]["disclaimer"].lower()
        )
        self.assertEqual(AnalysisSession.objects.count(), 1)

    def test_descriptive_statistics(self):
        response = self.client.post(
            "/api/datascience/statistics/",
            {"kind": "descriptive", "version": self.version["id"], "columns": ["revenue"]},
            format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        numeric = response.json()["output"]["numeric"][0]
        self.assertIn("mean", numeric)
        self.assertIn("skewness", numeric)

    def test_hypothesis_test_and_catalogue(self):
        response = self.client.post(
            "/api/datascience/hypothesis-tests/",
            {
                "version": self.version["id"],
                "test_type": "welch_t",
                "parameters": {
                    "value_column": "revenue",
                    "group_column": "region",
                    "group_a": "north",
                    "group_b": "south",
                },
            },
            format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        output = response.json()["output"]
        self.assertIn("p_value", output["result"])
        self.assertIn("null", output["hypotheses"])
        self.assertTrue(output["assumptions"])
        self.assertIsNotNone(output["confidence_interval"])
        catalogue = self.client.get("/api/datascience/hypothesis-tests/catalogue/").json()
        self.assertGreaterEqual(len(catalogue["results"]), 14)

    def test_correlation_endpoint(self):
        response = self.client.post(
            "/api/datascience/correlations/",
            {"version": self.version["id"], "columns": ["units", "revenue"], "method": "spearman"},
            format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        output = response.json()["output"]
        self.assertEqual(output["method"], "spearman")
        self.assertTrue(output["caveats"])
        self.assertEqual(output["n"][0][1], 75)

    def test_distribution_catalogue_and_evaluation(self):
        catalogue = self.client.get("/api/datascience/distributions/").json()
        self.assertGreaterEqual(len(catalogue["results"]), 12)
        response = self.client.post(
            "/api/datascience/distributions/",
            {
                "distribution": "normal",
                "action": "interval",
                "probability": {"lower": 0.025, "upper": 0.975},
            },
            format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertAlmostEqual(
            response.json()["output"]["interval"]["lower"], -1.959963984540054
        )

    def test_transformation_preview_then_execute_creates_a_version(self):
        steps = [
            {
                "operation": "fill_missing",
                "parameters": {"columns": ["units"], "strategy": "median"},
            },
            {
                "operation": "formula",
                "parameters": {"name": "revenue_per_unit", "expression": "revenue / units"},
            },
        ]
        preview = self.client.post(
            "/api/datascience/transformations/preview/",
            {"version": self.version["id"], "steps": steps, "limit": 10},
            format="json",
        )
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertEqual(preview.json()["output"]["preview"]["returned"], 10)
        self.assertEqual(DatasetVersion.objects.count(), 1)

        executed = self.client.post(
            "/api/datascience/transformations/",
            {"version": self.version["id"], "steps": steps},
            format="json",
        )
        self.assertEqual(executed.status_code, 201, executed.content)
        output_version = executed.json()["output_version"]
        self.assertEqual(output_version["version"], 2)
        self.assertEqual(output_version["source_type"], "transformed")
        self.assertEqual(DatasetVersion.objects.count(), 2)
        original = DatasetVersion.objects.get(pk=self.version["id"])
        self.assertEqual(original.version, 1)
        self.assertEqual(original.row_count, 80)
        self.assertNotEqual(original.checksum, output_version["checksum"])
        with self.assertRaises(ValueError):
            original.notes = "rewrite"
            original.save()

    def test_pipeline_can_be_saved_and_reused(self):
        response = self.client.post(
            "/api/datascience/pipelines/",
            {
                "project": self.project["id"],
                "name": "Clean units",
                "steps": [
                    {
                        "operation": "fill_missing",
                        "parameters": {"columns": ["units"], "strategy": "median"},
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        pipeline = response.json()
        executed = self.client.post(
            "/api/datascience/transformations/",
            {"version": self.version["id"], "pipeline": pipeline["id"]},
            format="json",
        )
        self.assertEqual(executed.status_code, 201, executed.content)
        self.assertEqual(executed.json()["output_version"]["version"], 2)

    def test_visualization_creation_and_export(self):
        response = self.client.post(
            "/api/datascience/visualizations/",
            {
                "project": self.project["id"],
                "version": self.version["id"],
                "chart_type": "bar",
                "title": "Revenue by region",
                "configuration": {
                    "x": "region",
                    "y": "revenue",
                    "aggregation": "mean",
                    "sort": "desc",
                },
            },
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        chart = response.json()
        self.assertEqual(len(chart["chart"]["data"]["categories"]), 4)
        artifact_id = chart["artifact"]["id"]
        export = self.client.get(f"/api/datascience/visualizations/{artifact_id}/export/?format=svg")
        self.assertEqual(export.status_code, 200, export.content[:200])
        self.assertIn(b"<svg", export.content)

    def test_report_generation(self):
        self.client.post(
            "/api/datascience/eda/",
            {"version": self.version["id"]},
            format="json",
        )
        self.client.post(
            "/api/datascience/visualizations/",
            {
                "project": self.project["id"],
                "version": self.version["id"],
                "chart_type": "bar",
                "title": "Revenue by region",
                "configuration": {"x": "region", "y": "revenue", "aggregation": "mean"},
            },
            format="json",
        )
        response = self.client.post(
            "/api/datascience/reports/",
            {
                "project": self.project["id"],
                "version": self.version["id"],
                "export_format": "markdown",
            },
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        report = response.json()
        self.assertTrue(report["download_url"])
        self.assertIn("dataset_versions", report["references"])
        section_ids = {section.get("id") for section in report["content"]["sections"]}
        self.assertIn("methodology", section_ids)
        self.assertTrue(any(str(section_id).startswith("chart-") for section_id in section_ids))
        html_export = self.client.get(f"/api/datascience/reports/{report['id']}/export/?format=html")
        self.assertEqual(html_export.status_code, 200)
        self.assertIn(b"data:image/svg+xml;base64", html_export.content)
        pdf_export = self.client.get(f"/api/datascience/reports/{report['id']}/export/?format=pdf")
        self.assertEqual(pdf_export.status_code, 200, pdf_export.content[:200])
        self.assertTrue(pdf_export.content.startswith(b"%PDF"))
        detail = self.client.get(f"/api/datascience/reports/{report['id']}/")
        self.assertEqual(detail.status_code, 200, detail.content)
        exported = self.client.get(f"/api/datascience/reports/{report['id']}/export/?format=html")
        self.assertEqual(exported.status_code, 200)
        self.assertIn(b"Reproducibility references", exported.content)

    def test_experiment_tracking_and_comparison(self):
        ids = []
        for strategy in ("drop", "median"):
            response = self.client.post(
                "/api/datascience/experiments/",
                {
                    "project": self.project["id"],
                    "version": self.version["id"],
                    "name": f"Missing strategy: {strategy}",
                    "analysis_type": "descriptive",
                    "configuration": {
                        "columns": ["units", "revenue"],
                        "missing_strategy": strategy,
                    },
                },
                format="json",
            )
            self.assertEqual(response.status_code, 201, response.content)
            ids.append(response.json()["id"])
        comparison = self.client.get(
            f"/api/datascience/experiments/compare/?ids={','.join(ids)}"
        )
        self.assertEqual(comparison.status_code, 200, comparison.content)
        rows = comparison.json()["results"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["results"] for row in rows))
        self.assertIn("library_versions", comparison.content.decode().lower())

    def test_experiment_missing_strategy_is_actually_executed(self):
        results = {}
        for strategy in ("drop", "median"):
            response = self.client.post(
                "/api/datascience/experiments/",
                {
                    "project": self.project["id"],
                    "version": self.version["id"],
                    "name": f"Units: {strategy}",
                    "analysis_type": "descriptive",
                    "configuration": {
                        "columns": ["units"],
                        "missing_strategy": strategy,
                    },
                },
                format="json",
            )
            self.assertEqual(response.status_code, 201, response.content)
            payload = response.json()
            self.assertEqual(payload["results"]["preprocessing"]["strategy"], strategy)
            numeric = payload["results"]["output"]["numeric"][0]
            results[strategy] = numeric["count"]
        self.assertEqual(results["drop"], 75)
        self.assertEqual(results["median"], 80)

    def test_artifact_endpoint_resolves_a_saved_chart(self):
        chart_response = self.client.post(
            "/api/datascience/visualizations/",
            {
                "project": self.project["id"],
                "version": self.version["id"],
                "chart_type": "bar",
                "configuration": {"x": "region", "y": "revenue", "aggregation": "mean"},
            },
            format="json",
        )
        self.assertEqual(chart_response.status_code, 201, chart_response.content)
        chart_id = chart_response.json()["artifact"]["id"]
        response = self.client.get(
            f"/api/datascience/artifacts/{chart_id}/?kind=visualization"
        )
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertEqual(payload["kind"], "visualization")
        self.assertEqual(payload["artifact"]["id"], chart_id)
        anonymous = APIClient()
        self.assertEqual(
            anonymous.get(f"/api/datascience/artifacts/{chart_id}/?kind=visualization").status_code,
            404,
        )

    def test_async_eda_job_completes_synchronously_in_tests(self):
        response = self.client.post(
            "/api/datascience/eda/",
            {"version": self.version["id"], "async": True},
            format="json",
        )
        self.assertEqual(response.status_code, 202, response.content)
        job_payload = response.json()["job"]
        job = DataScienceJob.objects.get(pk=job_payload["id"])
        self.assertEqual(job.status, "queued")
        run_now(job)
        job.refresh_from_db()
        self.assertEqual(job.status, "completed")
        self.assertIn("session", job.result)
        detail = self.client.get(f"/api/datascience/jobs/{job.pk}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["status"], "completed")

    def test_python_lab_refuses_dangerous_code_before_execution(self):
        status = self.client.get("/api/datascience/python-lab/").json()
        self.assertIn(status["sandbox"], {"bubblewrap", "reduced", "unavailable"})
        response = self.client.post(
            "/api/datascience/python-lab/",
            {"code": "import os\nos.listdir('/')"},
            format="json",
        )
        self.assertEqual(response.status_code, 400, response.content)
        self.assertIn("not allowed", response.json()["detail"])

    def test_notebook_creation_and_download(self):
        response = self.client.post(
            "/api/datascience/notebooks/",
            {"project": self.project["id"], "name": "Region analysis"},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        notebook = response.json()
        self.assertEqual(notebook["notebook"]["nbformat"], 4)
        download = self.client.get(f"/api/datascience/notebooks/{notebook['id']}/download/")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download["Content-Type"], "application/x-ipynb+json")

    def test_project_detail_lists_datasets_and_analyses(self):
        self.client.post(
            "/api/datascience/eda/", {"version": self.version["id"]}, format="json"
        )
        response = self.client.get(f"/api/datascience/projects/{self.project['id']}/")
        self.assertEqual(response.status_code, 200, response.content)
        payload = response.json()
        self.assertEqual(payload["project"]["dataset_count"], 1)
        self.assertEqual(payload["project"]["analysis_count"], 1)
        self.assertEqual(len(payload["recent_analyses"]), 1)
        self.assertNotIn("result", payload["recent_analyses"][0])

    def test_anonymous_projects_are_session_scoped(self):
        other = APIClient()
        response = other.get(f"/api/datascience/projects/{self.project['id']}/")
        self.assertEqual(response.status_code, 404)
        other_upload = other.get(
            f"/api/datascience/versions/{self.version['id']}/preview/"
        )
        self.assertEqual(other_upload.status_code, 404)

    def test_signed_in_projects_are_user_scoped(self):
        user_model = get_user_model()
        alice = user_model.objects.create_user("alice", password="a-secure-password-1")
        bob = user_model.objects.create_user("bob", password="a-secure-password-2")
        alice_client = APIClient()
        alice_client.force_authenticate(alice)
        created = alice_client.post(
            "/api/datascience/projects/", {"name": "Alice project"}, format="json"
        )
        self.assertEqual(created.status_code, 201, created.content)
        project_id = created.json()["project"]["id"]
        bob_client = APIClient()
        bob_client.force_authenticate(bob)
        self.assertEqual(
            bob_client.get(f"/api/datascience/projects/{project_id}/").status_code, 404
        )
        self.assertEqual(
            bob_client.get("/api/datascience/projects/").json()["count"], 0
        )

    def test_cannot_share_another_visitors_workbench_dataset(self):
        # Another anonymous session uploads to the workbench; this session must
        # not be able to pull it into its own project by guessing the id.
        stranger = APIClient()
        upload = stranger.post(
            "/api/datasets/upload/",
            {"file": SimpleUploadedFile("theirs.csv", sales_csv(20), content_type="text/csv"), "name": "Theirs"},
            format="multipart",
        )
        self.assertEqual(upload.status_code, 201, upload.content)
        response = self.client.post(
            "/api/datascience/datasets/share/",
            {"project": self.project["id"], "core_dataset": upload.json()["id"]},
            format="json",
        )
        self.assertEqual(response.status_code, 404, response.content)

    def test_workbench_dataset_is_shared_by_reference(self):
        from core.models import Dataset as CoreDataset

        workbench = self.client.post(
            "/api/datasets/upload/",
            {"file": SimpleUploadedFile("shared.csv", sales_csv(20), content_type="text/csv"), "name": "Shared"},
            format="multipart",
        )
        self.assertEqual(workbench.status_code, 201, workbench.content)
        core_id = workbench.json()["id"]
        response = self.client.post(
            "/api/datascience/datasets/share/",
            {"project": self.project["id"], "core_dataset": core_id},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        payload = response.json()
        self.assertEqual(payload["version"]["source_type"], "shared")
        version = DatasetVersion.objects.get(pk=payload["version"]["id"])
        core = CoreDataset.objects.get(pk=core_id)
        self.assertEqual(version.file.name, core.file.name)
        self.assertEqual(version.row_count, 20)
        storage_name = core.file.name
        deleted = self.client.delete(f"/api/datascience/datasets/{payload['dataset']['id']}/")
        self.assertEqual(deleted.status_code, 204, deleted.content)
        core.refresh_from_db()
        self.assertTrue(core.file.storage.exists(storage_name))

    def test_dataset_can_be_opened_in_the_workbench(self):
        response = self.client.post(
            f"/api/datascience/datasets/{self.dataset['id']}/to-workbench/",
            {},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        payload = response.json()
        self.assertEqual(payload["dataset"]["n_rows"], 80)
        self.assertIn("same stored CSV", payload["note"])
        # The workbench copy belongs to this session, not to everyone.
        workbench_id = payload["dataset"]["id"]
        self.assertIn(workbench_id, [row["id"] for row in self.client.get("/api/datasets/").json()])
        self.assertEqual(APIClient().get(f"/api/datasets/{workbench_id}/").status_code, 404)

    def test_version_comparison(self):
        self.client.post(
            "/api/datascience/transformations/",
            {
                "version": self.version["id"],
                "steps": [
                    {
                        "operation": "select_columns",
                        "parameters": {"columns": ["region", "revenue"]},
                    }
                ],
            },
            format="json",
        )
        versions = self.client.get(
            f"/api/datascience/datasets/{self.dataset['id']}/versions/"
        ).json()["results"]
        second = next(entry for entry in versions if entry["version"] == 2)
        compare = self.client.get(
            f"/api/datascience/versions/compare/?a={self.version['id']}&b={second['id']}"
        )
        self.assertEqual(compare.status_code, 200, compare.content)
        payload = compare.json()
        self.assertEqual(payload["columns"], [5, 2])
        self.assertIn("units", payload["schema"]["removed"])
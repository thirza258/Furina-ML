"""End-to-end local training against the shared core.ml engine.

Skipped automatically when the ML stack is not installed, so the basic unit
suite still runs on a bare Python. The release workflow installs the full
requirements, so this path is covered there.
"""

from __future__ import annotations

import csv
import tempfile
import time
import unittest
from pathlib import Path

from app.execution.base import TrainingRequest
from app.execution.local import LocalExecutionProvider
from app.local.evaluation import evaluate
from app.local.inference import model_input_schema, predict_rows
from app.services.datasets import DatasetService
from app.services.experiments import ExperimentStore
from app.services.models import ModelService
from app.services.projects import ProjectStore

try:
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    import xgboost  # noqa: F401
    import lightgbm  # noqa: F401
    import yaml  # noqa: F401

    HAS_STACK = True
except ImportError:  # pragma: no cover
    HAS_STACK = False


def write_dataset(path: Path, rows: int = 160) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["signal", "noise", "segment"])
        for index in range(rows):
            signal = (index % 40) / 40.0
            label = "high" if signal > 0.5 else "low"
            writer.writerow([signal, (index * 7) % 13, label])
    return path


@unittest.skipUnless(HAS_STACK, "the shared ML stack is not installed")
class LocalTrainingIntegrationTests(unittest.TestCase):
    def test_full_local_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            projects = ProjectStore(workspace)
            project = projects.create("Integration")
            source = write_dataset(Path(directory) / "train.csv")
            datasets = DatasetService(project)
            record = datasets.import_file(source, name="signal")
            self.assertTrue(record.profiled)
            datasets.set_target(record, "segment")

            provider = LocalExecutionProvider(workspace, project_store=projects)
            self.addCleanup(provider.shutdown)
            request = TrainingRequest(
                project_id=project.id,
                project_name=project.name,
                dataset_id=record.id,
                dataset_name=record.name,
                dataset_file=str(record.path),
                dataset_rows=record.rows,
                name="Integration fit",
                target_column="segment",
                feature_columns=["signal", "noise"],
                algorithm="logistic_regression",
                task_type="classification",
                test_size=0.25,
                cv_folds=0,
                hyperparameters={"max_iter": 200},
            )
            job_id = provider.submit_training(request)
            deadline = time.time() + 60
            job = None
            while time.time() < deadline:
                job = provider.get_status(job_id)
                if job and job.get("state") in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.05)
            self.assertIsNotNone(job)
            self.assertEqual(job["state"], "completed", job.get("error"))
            self.assertGreater(job["metrics"].get("accuracy", 0), 0.8)
            self.assertTrue(job["artifact_file"])
            self.assertTrue(job["report_file"])
            self.assertIn("Training completed", provider.get_logs(job_id))

            artifact = ExperimentStore(project).artifact_path(job)
            self.assertTrue(artifact.is_file())
            evaluation = evaluate(artifact, record.path)
            self.assertGreater(evaluation["metrics"].get("accuracy", 0), 0.8)
            self.assertEqual(evaluation["rows"], record.rows)
            self.assertTrue(evaluation["confusion_matrix"]["labels"])

            schema = model_input_schema(artifact)
            self.assertEqual(
                [field["name"] for field in schema["input_schema"]],
                ["signal", "noise"],
            )
            row = {field["name"]: field["default"] for field in schema["input_schema"]}
            prediction = predict_rows(artifact, [row])
            self.assertIn(prediction[0]["prediction"], ("low", "high"))
            self.assertTrue(prediction[0]["probabilities"])

            model = ModelService(project).register_experiment(job)
            self.assertTrue(Path(model["path"]).is_file())
            models = ModelService(project).list()
            self.assertEqual(len(models), 2)  # the experiment artifact + registered copy
            self.assertTrue(any(model["source"] == "registered" for model in models))

    def test_failed_fit_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            projects = ProjectStore(workspace)
            project = projects.create("Broken")
            source = write_dataset(Path(directory) / "train.csv", rows=40)
            datasets = DatasetService(project)
            record = datasets.import_file(source, name="signal")
            provider = LocalExecutionProvider(workspace, project_store=projects)
            self.addCleanup(provider.shutdown)
            request = TrainingRequest(
                project_id=project.id,
                dataset_id=record.id,
                dataset_name=record.name,
                dataset_file=str(record.path),
                name="Bad column",
                target_column="does_not_exist",
                feature_columns=["signal"],
                algorithm="logistic_regression",
                task_type="classification",
            )
            job_id = provider.submit_training(request)
            deadline = time.time() + 30
            job = None
            while time.time() < deadline:
                job = provider.get_status(job_id)
                if job and job.get("state") in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.05)
            self.assertEqual(job["state"], "failed")
            self.assertIn("does_not_exist", job["error"])
            self.assertTrue(job["suggested_action"])


if __name__ == "__main__":
    unittest.main()
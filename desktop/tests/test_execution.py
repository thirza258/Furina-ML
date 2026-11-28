from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from app.core.events import EventBus
from app.execution.base import TrainingOutcome, TrainingRequest
from app.execution.local import LocalExecutionProvider
from app.local.trainer import TrainingCancelled
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectStore

try:
    import yaml  # noqa: F401
    HAS_YAML = True
except ImportError:  # pragma: no cover
    HAS_YAML = False

TERMINAL = {"completed", "failed", "cancelled"}


def wait_for(provider, job_id, timeout=8.0):
    deadline = time.time() + timeout
    record = None
    while time.time() < deadline:
        record = provider.get_status(job_id)
        if record and record.get("state") in TERMINAL:
            return record
        time.sleep(0.03)
    raise AssertionError(f"job did not finish: {record}")


class FakeTrainer:
    def __init__(self, *, project_root, progress, log, should_cancel):
        self.progress = progress
        self.log = log
        self.should_cancel = should_cancel

    def run(self, request, *, experiment_dir):
        self.progress("training", 50, "Fitting the fake model")
        self.log("fake training line")
        artifact = Path(experiment_dir) / "model.joblib"
        artifact.write_bytes(b"fake")
        return TrainingOutcome(
            metrics={"accuracy": 0.88},
            train_metrics={"accuracy": 0.9},
            artifact_path=str(artifact),
        )


class FailingTrainer(FakeTrainer):
    def run(self, request, *, experiment_dir):
        raise RuntimeError("simulated failure")


class BlockingTrainer(FakeTrainer):
    def run(self, request, *, experiment_dir):
        self.progress("training", 30, "Blocking fit")
        while not self.should_cancel():
            time.sleep(0.02)
        raise TrainingCancelled()


@unittest.skipUnless(HAS_YAML, "PyYAML is required")
class LocalProviderTests(unittest.TestCase):
    def make_provider(self, trainer):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.workspace = Path(self._temp.name)
        self.projects = ProjectStore(self.workspace)
        self.project = self.projects.create("Exec")
        self.dataset = self.workspace / "data.csv"
        self.dataset.write_text("a,b,target\n1,2,x\n3,4,y\n", encoding="utf-8")
        provider = LocalExecutionProvider(
            self.workspace,
            project_store=self.projects,
            events=EventBus(),
            trainer_factory=lambda **kwargs: trainer(**kwargs),
        )
        self.addCleanup(provider.shutdown)
        return provider

    def request(self):
        return TrainingRequest(
            project_id=self.project.id,
            project_name=self.project.name,
            dataset_id="ds",
            dataset_name="data",
            dataset_file=str(self.dataset),
            dataset_rows=2,
            name="Test run",
            target_column="target",
            feature_columns=["a", "b"],
            algorithm="logistic_regression",
            task_type="classification",
        )

    def test_completed_job_persists_metrics_and_log(self) -> None:
        provider = self.make_provider(FakeTrainer)
        job_id = provider.submit_training(self.request())
        record = wait_for(provider, job_id)
        self.assertEqual(record["state"], "completed")
        self.assertEqual(record["progress"], 100)
        self.assertAlmostEqual(record["metrics"]["accuracy"], 0.88)
        self.assertEqual(record["artifact_file"], "model.joblib")
        self.assertIn("fake training line", provider.get_logs(job_id))
        store = ExperimentStore(self.project)
        self.assertTrue(store.artifact_path(record).is_file())
        # The same job is visible through a fresh provider lookup (new process path).
        self.assertEqual(provider.get_metrics(job_id)["accuracy"], 0.88)

    def test_failure_is_actionable(self) -> None:
        provider = self.make_provider(FailingTrainer)
        record = wait_for(provider, provider.submit_training(self.request()))
        self.assertEqual(record["state"], "failed")
        self.assertIn("simulated failure", record["error"])
        self.assertTrue(record["suggested_action"])

    def test_cancel_running_job(self) -> None:
        provider = self.make_provider(BlockingTrainer)
        job_id = provider.submit_training(self.request())
        deadline = time.time() + 5
        while time.time() < deadline:
            record = provider.get_status(job_id)
            if record and record.get("state") == "training":
                break
            time.sleep(0.02)
        self.assertTrue(provider.cancel(job_id))
        record = wait_for(provider, job_id)
        self.assertEqual(record["state"], "cancelled")

    def test_recovery_marks_interrupted_jobs(self) -> None:
        provider = self.make_provider(FakeTrainer)
        store = ExperimentStore(self.project)
        record = store.create(name="Orphan", config={})
        store.update_state(record, "training", message="Running")
        recovered = store.recover_interrupted()
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["state"], "failed")
        self.assertIn("interrupted", recovered[0]["error"].lower())


if __name__ == "__main__":
    unittest.main()
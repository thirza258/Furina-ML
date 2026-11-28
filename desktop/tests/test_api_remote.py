from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.api.client import ApiClient, ApiError, normalize_base_url
from app.core.config import ServerConfig
from app.core.events import EventBus
from app.core.secrets import SecureStore
from app.execution.base import TrainingRequest
from app.execution.remote import RemoteExecutionProvider
from app.services.projects import ProjectStore

try:
    import yaml  # noqa: F401
    HAS_YAML = True
except ImportError:  # pragma: no cover
    HAS_YAML = False

TERMINAL = {"completed", "failed", "cancelled"}


class FakeResponse:
    def __init__(self, status=200, payload=None, content=b"", text=""):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self._content = content
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def iter_content(self, chunk_size=1024):
        if self._content:
            yield self._content


class FakeCookies:
    def get(self, key):
        return "csrf-token" if key == "csrftoken" else None


class FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.cookies = FakeCookies()
        self.responses = list(responses)
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        if not self.responses:
            raise AssertionError(f"unexpected request {method} {url}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class UrlTests(unittest.TestCase):
    def test_normalize(self) -> None:
        self.assertEqual(normalize_base_url("https://x.test/"), "https://x.test")
        self.assertEqual(normalize_base_url("https://x.test/api/"), "https://x.test")
        self.assertEqual(normalize_base_url("http://localhost:8000"), "http://localhost:8000")

    def test_plain_http_remote_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_base_url("http://furina.example.com")
        self.assertEqual(
            normalize_base_url(
                "http://furina.example.com", allow_insecure_http=True
            ),
            "http://furina.example.com",
        )

    def test_credentials_in_url_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_base_url("https://user:pass@example.com")

    def test_missing_scheme_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_base_url("furina.example.com")


class ClientTests(unittest.TestCase):
    def test_health_and_error_mapping(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"status": "ok", "version": "2.0.0"}),
                FakeResponse(401, {"detail": "Authentication credentials were not provided."}),
            ]
        )
        client = ApiClient("https://x.test", token="secret", session=session)
        health = client.health()
        self.assertEqual(health["version"], "2.0.0")
        with self.assertRaises(ApiError) as context:
            client.list_runs()
        self.assertEqual(context.exception.status, 401)
        self.assertTrue(context.exception.suggestion)
        method, url, kwargs = session.requests[0]
        self.assertEqual(method, "GET")
        self.assertEqual(url, "https://x.test/api/health/")
        self.assertIn("Authorization", kwargs["headers"])
        self.assertNotIn("secret", url)

    def test_login_sets_csrf_header(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"authenticated": False, "registration_open": True}),
                FakeResponse(200, {"authenticated": True}),
            ]
        )
        client = ApiClient(
            "https://x.test",
            username="ada",
            password="pw",
            session=session,
        )
        client.login()
        method, url, kwargs = session.requests[1]
        self.assertEqual(method, "POST")
        self.assertIn("/api/auth/login/", url)
        self.assertEqual(kwargs["headers"].get("X-CSRFToken"), "csrf-token")
        self.assertEqual(kwargs["json"], {"username": "ada", "password": "pw"})

    def test_download_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "model.joblib"
            session = FakeSession([FakeResponse(200, content=b"artifact")])
            client = ApiClient("https://x.test", session=session)
            client.download_model("run-1", destination)
            self.assertEqual(destination.read_bytes(), b"artifact")

    def test_non_json_error_is_readable(self) -> None:
        session = FakeSession(
            [FakeResponse(502, ValueError("bad json"), text="<html>Bad gateway</html>")]
        )
        client = ApiClient("https://x.test", session=session)
        with self.assertRaises(ApiError) as context:
            client.health()
        self.assertIn("Bad gateway", context.exception.message)


class FakeRemoteClient:
    def __init__(self):
        self.trained = []
        self.downloaded = []

    def authenticate(self):
        return None

    def health(self):
        return {"status": "ok", "version": "2.0.0"}

    def upload_dataset(self, path, name=""):
        return {"id": "uploaded-dataset"}

    def train(self, payload):
        self.trained.append(payload)
        return {
            "id": "run-1",
            "metrics": {"accuracy": 0.91},
            "train_metrics": {"accuracy": 0.95},
            "classes": ["a", "b"],
            "confusion_matrix": None,
            "per_class": None,
            "feature_importance": None,
            "permutation_importance": None,
            "input_schema": [],
            "warnings": [],
        }

    def download_model(self, run_id, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"remote-model")
        self.downloaded.append(destination)
        return destination

    def download_report(self, run_id, destination):
        Path(destination).write_text("# report", encoding="utf-8")
        return Path(destination)


@unittest.skipUnless(HAS_YAML, "PyYAML is required")
class RemoteProviderTests(unittest.TestCase):
    def test_remote_training_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            projects = ProjectStore(workspace)
            project = projects.create("Remote")
            dataset = workspace / "data.csv"
            dataset.write_text("a,target\n1,x\n", encoding="utf-8")
            fake = FakeRemoteClient()
            server = ServerConfig(
                id="srv-test",
                name="Test server",
                base_url="https://remote.test",
                auth_mode="none",
            )
            provider = RemoteExecutionProvider(
                workspace,
                server,
                SecureStore(workspace / "secrets"),
                project_store=projects,
                events=EventBus(),
                client_factory=lambda *args, **kwargs: fake,
            )
            self.addCleanup(provider.shutdown)
            request = TrainingRequest(
                project_id=project.id,
                dataset_id="ds",
                dataset_name="data",
                dataset_file=str(dataset),
                remote_dataset_id="ds-1",
                name="Remote run",
                target_column="target",
                feature_columns=["a"],
                algorithm="logistic_regression",
                task_type="classification",
            )
            job_id = provider.submit_training(request)
            deadline = time.time() + 8
            record = None
            while time.time() < deadline:
                record = provider.get_status(job_id)
                if record and record["state"] in TERMINAL:
                    break
                time.sleep(0.03)
            self.assertIsNotNone(record)
            self.assertEqual(record["state"], "completed")
            self.assertEqual(record["remote_run_id"], "run-1")
            self.assertAlmostEqual(record["metrics"]["accuracy"], 0.91)
            self.assertEqual(record["artifact_file"], "model.joblib")
            self.assertTrue(fake.trained)
            self.assertEqual(fake.trained[0]["dataset_id"], "ds-1")
            self.assertEqual(fake.trained[0]["algorithm"], "logistic_regression")
            from app.services.experiments import ExperimentStore

            self.assertTrue(
                ExperimentStore(project).artifact_path(record).is_file()
            )


if __name__ == "__main__":
    unittest.main()
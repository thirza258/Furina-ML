from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from app.core.config import AppConfig, ServerConfig, TrainingDefaults
from app.core.events import EventBus
from app.core.logging import redact
from app.core.paths import human_size, is_within, safe_filename, slugify
from app.core.secrets import SecureStore
from app.version import APP_VERSION, is_newer, version_tuple


class PathTests(unittest.TestCase):
    def test_inside_and_outside(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "workspace"
            root.mkdir()
            child = root / "projects" / "a"
            child.mkdir(parents=True)
            self.assertTrue(is_within(child, root))
            self.assertTrue(is_within(root, root))
            self.assertFalse(is_within(root / ".." / "escape", root))
            self.assertFalse(is_within(Path("/etc/passwd"), root))

    def test_filename_and_slug(self) -> None:
        self.assertEqual(safe_filename("../../evil.csv"), "evil.csv")
        self.assertNotIn("/", safe_filename("a/b.csv"))
        self.assertEqual(slugify("My First Model!"), "my-first-model")
        self.assertEqual(slugify("---"), "project")

    def test_human_size(self) -> None:
        self.assertEqual(human_size(0), "0 B")
        self.assertIn("MB", human_size(5 * 1024 * 1024))


class ConfigTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = AppConfig(
                workspace=str(Path(directory) / "ws"),
                platform_mode="hybrid",
                theme="dark",
                servers=[
                    ServerConfig(
                        id="srv-1",
                        name="GPU",
                        base_url="https://furina.example.com",
                        auth_mode="token",
                        saved_secret=True,
                    )
                ],
                training=TrainingDefaults(test_size=0.3, cv_folds=5),
            )
            config.save(path)
            loaded = AppConfig.load(path)
            self.assertEqual(loaded.workspace, config.workspace)
            self.assertEqual(loaded.theme, "dark")
            self.assertEqual(loaded.platform_mode, "hybrid")
            self.assertEqual(loaded.servers[0].base_url, "https://furina.example.com")
            self.assertEqual(loaded.training.cv_folds, 5)
            self.assertEqual(loaded.training.test_size, 0.3)
            raw = json.loads(path.read_text())
            self.assertNotIn("password", json.dumps(raw).lower())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_invalid_values_are_clamped(self) -> None:
        config = AppConfig.from_dict(
            {
                "theme": "neon",
                "platform_mode": "wat",
                "poll_interval_ms": 1,
                "monitor_interval_ms": 999999,
                "servers": [{"base_url": ""}, {"name": "ok", "base_url": "https://x.test"}],
            }
        )
        self.assertEqual(config.theme, "system")
        # An unknown mode falls back to local: training stays on this computer.
        self.assertEqual(config.platform_mode, "local")
        self.assertGreaterEqual(config.poll_interval_ms, 250)
        self.assertLessEqual(config.monitor_interval_ms, 30000)
        self.assertEqual(len(config.servers), 1)

    def test_training_defaults_to_local_in_every_mode(self) -> None:
        self.assertEqual(AppConfig().platform(), "local")
        self.assertEqual(AppConfig().providers_allowed(), (True, False))
        hybrid = AppConfig.from_dict({"platform_mode": "hybrid"})
        self.assertEqual(hybrid.providers_allowed(), (True, True))
        # The retired remote-only mode keeps servers available without replacing local.
        legacy = AppConfig.from_dict({"platform_mode": "remote"})
        self.assertEqual(legacy.platform(), "hybrid")
        self.assertEqual(legacy.providers_allowed(), (True, True))

    def test_corrupt_file_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text("{not json", encoding="utf-8")
            config = AppConfig.load(path)
            self.assertFalse(config.onboarding_complete)
            backups = list(Path(directory).glob("config.json.broken-*"))
            self.assertEqual(len(backups), 1)


class SecretsTests(unittest.TestCase):
    def test_fallback_file_is_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SecureStore(Path(directory))
            store._keyring = None  # force the fallback path deterministically
            store.set("server:one:token", "sensitive-value")
            self.assertEqual(store.get("server:one:token"), "sensitive-value")
            self.assertTrue(store.has("server:one:token"))
            if os.name == "posix":
                self.assertEqual(
                    stat.S_IMODE(store.fallback_path.stat().st_mode), 0o600
                )
            store.delete("server:one:token")
            self.assertIsNone(store.get("server:one:token"))


class RedactionTests(unittest.TestCase):
    def test_credentials_are_redacted(self) -> None:
        payload = {
            "token": "abc",
            "nested": {"password": "hunter2", "name": "safe"},
            "url": "https://user:pass@example.com/api",
            "authorization": "Bearer abcdefghijklmnop",
        }
        cleaned = redact(payload)
        self.assertEqual(cleaned["token"], "[redacted]")
        self.assertEqual(cleaned["nested"]["password"], "[redacted]")
        self.assertEqual(cleaned["nested"]["name"], "safe")
        self.assertNotIn("user:pass", cleaned["url"])
        self.assertIn("[redacted]", cleaned["authorization"])


class EventBusTests(unittest.TestCase):
    def test_publish_and_unsubscribe(self) -> None:
        bus = EventBus()
        received = []
        unsubscribe = bus.subscribe("topic", received.append)
        bus.publish("topic", {"value": 1})
        subscribe_all = []
        bus.subscribe("*", subscribe_all.append)
        bus.publish("other", {"value": 2})
        unsubscribe()
        bus.publish("topic", {"value": 3})
        self.assertEqual(received, [{"value": 1}])
        self.assertEqual(len(subscribe_all), 2)
        bus.clear()
        bus.publish("topic", {"value": 4})
        self.assertEqual(len(subscribe_all), 2)


class VersionTests(unittest.TestCase):
    def test_newer(self) -> None:
        self.assertTrue(is_newer("1.2.0", "1.1.9"))
        self.assertFalse(is_newer("1.2.0", "1.2.0"))
        self.assertFalse(is_newer("1.2.0", "1.2.1"))
        self.assertTrue(is_newer("v2.0.0", "1.9.9"))
        self.assertEqual(version_tuple("v1.2.3-beta"), (1, 2, 3))
        self.assertEqual(version_tuple(APP_VERSION)[0], 1)


if __name__ == "__main__":
    unittest.main()
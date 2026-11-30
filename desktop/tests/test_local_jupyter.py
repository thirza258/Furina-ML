"""The private local Jupyter server, its dispatcher, and always-local training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import jupyter_entry
from app.local import jupyter as local_jupyter
from app.local.jupyter import (
    SERVER_FLAG,
    JupyterError,
    LocalJupyter,
    ServerInfo,
    copy_templates,
    jupyter_available,
)


class TemporaryHome(unittest.TestCase):
    """Every test gets its own desktop home, so logs never land in the real one."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self._env = mock.patch.dict(os.environ, {"FURINA_DESKTOP_HOME": str(self.root / "home")})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        _release_log_files(self.root)
        self._directory.cleanup()


def _release_log_files(root: Path) -> None:
    """Close the app's log files if they were opened under root.

    ``setup_logging`` (run by ``AppContext.build``) configures file handlers once
    per process; Windows cannot delete a temporary home while they hold its logs
    open. Dropping them lets the next ``setup_logging`` configure afresh.
    """
    import logging

    from app.core import logging as app_logging

    logger = logging.getLogger("furina")
    base = root.resolve()
    if not any(
        Path(getattr(handler, "baseFilename", "") or "/").resolve().is_relative_to(base)
        for handler in logger.handlers
    ):
        return
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    app_logging._CONFIGURED = False


class TemplateCopyTests(TemporaryHome):
    def _templates(self) -> Path:
        source = self.root / "templates"
        (source / "course").mkdir(parents=True)
        (source / "course" / "01_lesson.ipynb").write_text("original", encoding="utf-8")
        (source / "course" / "helper.py").write_text("x = 1", encoding="utf-8")
        (source / "tools").mkdir()
        (source / "tools" / "check.py").write_text("tooling", encoding="utf-8")
        (source / "README.md").write_text("authoring notes", encoding="utf-8")
        return source

    def test_copies_course_files_and_skips_tooling(self) -> None:
        target = self.root / "workspace" / "notebooks"
        copied = copy_templates(self._templates(), target)
        self.assertEqual(copied, 2)
        self.assertTrue((target / "course" / "01_lesson.ipynb").is_file())
        self.assertTrue((target / "course" / "helper.py").is_file())
        self.assertFalse((target / "tools").exists())
        self.assertFalse((target / "README.md").exists())

    def test_never_overwrites_a_learners_copy_and_restores_a_deleted_one(self) -> None:
        source, target = self._templates(), self.root / "workspace" / "notebooks"
        copy_templates(source, target)
        lesson = target / "course" / "01_lesson.ipynb"
        lesson.write_text("my edits", encoding="utf-8")
        (target / "course" / "helper.py").unlink()
        self.assertEqual(copy_templates(source, target), 1)
        self.assertEqual(lesson.read_text(encoding="utf-8"), "my edits")
        self.assertTrue((target / "course" / "helper.py").is_file())


class ServerSetupTests(TemporaryHome):
    def setUp(self) -> None:
        super().setUp()
        self.jupyter = LocalJupyter(self.root / "workspace", home=self.root / "home" / "jupyter")

    def test_command_binds_loopback_and_keeps_the_token_out_of_argv(self) -> None:
        command = self.jupyter.server_command()
        self.assertEqual(command[:3], [sys.executable, "-m", "notebook"])
        self.assertIn("--ServerApp.ip=127.0.0.1", command)
        self.assertIn("--ServerApp.port=0", command)
        self.assertIn("--ServerApp.terminals_enabled=False", command)
        self.assertIn(f"--ServerApp.root_dir={self.jupyter.root_dir}", command)
        env = self.jupyter.server_env("secret-token")
        self.assertEqual(env["JUPYTER_TOKEN"], "secret-token")
        self.assertFalse(any("secret-token" in part for part in command))

    def test_environment_is_private_and_ignores_a_global_jupyter(self) -> None:
        with mock.patch.dict(os.environ, {"JUPYTER_PATH": "/somewhere/else", "JUPYTERLAB_DIR": "/x"}):
            env = self.jupyter.server_env("t")
        home = self.root / "home" / "jupyter"
        self.assertEqual(env["JUPYTER_CONFIG_DIR"], str(home / "config"))
        self.assertEqual(env["JUPYTER_DATA_DIR"], str(home / "data"))
        self.assertEqual(env["JUPYTER_RUNTIME_DIR"], str(home / "runtime"))
        self.assertEqual(env["JUPYTER_PATH"], str(home / "data"))
        self.assertNotIn("JUPYTERLAB_DIR", env)

    def test_packaged_build_runs_the_server_through_its_own_executable(self) -> None:
        bundle = self.root / "bundle"
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
            local_jupyter, "bundled_root", return_value=bundle
        ):
            command = self.jupyter.server_command()
            env = self.jupyter.server_env("t")
        self.assertEqual(command[:2], [sys.executable, SERVER_FLAG])
        self.assertEqual(env["JUPYTERLAB_DIR"], str(bundle / "share" / "jupyter" / "lab"))
        self.assertIn(str(bundle / "share" / "jupyter"), env["JUPYTER_PATH"].split(os.pathsep))

    def test_prepare_registers_the_python_kernel_names_the_courses_use(self) -> None:
        self.jupyter.prepare()
        for name in ("python", "python3"):
            spec = json.loads((self.jupyter.data_dir / "kernels" / name / "kernel.json").read_text())
            self.assertEqual(spec["argv"][:3], [sys.executable, "-m", "ipykernel_launcher"])
            self.assertIn("{connection_file}", spec["argv"])
        settings = self.jupyter.settings_dir / "@jupyterlab" / "apputils-extension"
        self.assertFalse(json.loads((settings / "notification.jupyterlab-settings").read_text())["checkForUpdates"])
        self.assertTrue(self.jupyter.root_dir.is_dir())

    def test_urls_stay_inside_the_notebooks_folder(self) -> None:
        self.jupyter.root_dir.mkdir(parents=True)
        info = ServerInfo(port=8123, base_url="/", token="a b", root_dir=self.jupyter.root_dir, pid=1)
        lesson = self.jupyter.root_dir / "course one" / "01 lesson.ipynb"
        self.assertEqual(
            self.jupyter.notebook_url(info, lesson),
            "http://127.0.0.1:8123/notebooks/course%20one/01%20lesson.ipynb",
        )
        self.assertEqual(self.jupyter.tree_url(info), "http://127.0.0.1:8123/tree")
        with self.assertRaises(JupyterError):
            self.jupyter.notebook_url(info, self.root / "elsewhere.ipynb")

    def test_the_browser_gets_the_token_from_a_private_file_not_a_url(self) -> None:
        self.jupyter.prepare()
        info = ServerInfo(port=8123, base_url="/", token="s3cr3t-t0ken", root_dir=self.jupyter.root_dir, pid=1)
        lesson = self.jupyter.root_dir / "course" / "01.ipynb"
        url = self.jupyter.notebook_url(info, lesson)
        self.assertNotIn(info.token, url)
        launcher = self.jupyter.browser_launcher(info, url)
        self.assertEqual(launcher.parent, self.jupyter.runtime_dir)
        page = launcher.read_text(encoding="utf-8")
        self.assertIn(f"{url}?token={info.token}", page)
        if os.name == "posix":
            self.assertEqual(launcher.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(JupyterError):
            self.jupyter.browser_launcher(info, "https://example.test/notebooks/x.ipynb")

    def test_stale_server_files_are_removed(self) -> None:
        self.jupyter.runtime_dir.mkdir(parents=True)
        stale = self.jupyter.runtime_dir / "jpserver-999999.json"
        stale.write_text("{}", encoding="utf-8")
        alive = self.jupyter.runtime_dir / f"jpserver-{os.getpid()}.json"
        alive.write_text("{}", encoding="utf-8")
        self.assertEqual(self.jupyter.cleanup_stale(), 1)
        self.assertFalse(stale.exists())
        self.assertTrue(alive.exists())


class DispatchTests(unittest.TestCase):
    def test_desktop_arguments_are_not_dispatched(self) -> None:
        self.assertIsNone(jupyter_entry.maybe_dispatch([]))
        self.assertIsNone(jupyter_entry.maybe_dispatch(["--smoke-test", "--skip-onboarding"]))

    def test_server_and_kernel_arguments_are_dispatched(self) -> None:
        with mock.patch.object(jupyter_entry, "_run_server", return_value=0) as server, mock.patch.object(
            jupyter_entry, "_run_kernel", return_value=0
        ) as kernel:
            self.assertEqual(jupyter_entry.maybe_dispatch([SERVER_FLAG, "--no-browser"]), 0)
            server.assert_called_once_with(["--no-browser"])
            self.assertEqual(jupyter_entry.maybe_dispatch(["-m", "ipykernel_launcher", "-f", "c.json"]), 0)
            kernel.assert_called_with(["-f", "c.json"])
            self.assertEqual(jupyter_entry.maybe_dispatch(["--furina-kernel", "-f", "d.json"]), 0)
            kernel.assert_called_with(["-f", "d.json"])


@unittest.skipUnless(jupyter_available(), "the Jupyter server is not installed")
class LocalServerIntegrationTests(TemporaryHome):
    def test_server_runs_a_cell_and_stops(self) -> None:
        jupyter = LocalJupyter(self.root / "workspace", home=self.root / "home" / "jupyter")
        jupyter.start()
        try:
            info = jupyter.wait_ready(timeout=120)
            self.assertEqual(info.root_dir.resolve(), jupyter.root_dir.resolve())
            self.assertIn("42", jupyter.execute(info, "print(6 * 7)", timeout=120))
            self.assertNotIn(info.token, jupyter.log_path.read_text(errors="replace"))
        finally:
            jupyter.stop()
        self.assertFalse(jupyter.is_running())
        self.assertEqual(list(jupyter.runtime_dir.glob("jpserver-*.json")), [])
        self.assertEqual(list(jupyter.runtime_dir.glob(f"{local_jupyter.OWNER_PREFIX}*")), [])

    def test_a_server_orphaned_by_a_dead_desktop_is_shut_down(self) -> None:
        home = self.root / "home" / "jupyter"
        crashed = LocalJupyter(self.root / "workspace", home=home)
        crashed.start()
        process = crashed._process
        try:
            crashed.wait_ready(timeout=120)
            owner_file = crashed._owner_file(process.pid)
            self.assertEqual(owner_file.read_text(encoding="utf-8"), str(os.getpid()))
            relaunched = LocalJupyter(self.root / "workspace", home=home)

            # Another live desktop still owns it, or nobody recorded an owner: leave it.
            owner_file.write_text(str(os.getppid()), encoding="utf-8")
            self.assertEqual(relaunched.reap_orphans(), 0)
            owner_file.unlink()
            self.assertEqual(relaunched.reap_orphans(), 0)
            self.assertIsNone(process.poll())

            # The desktop that started it has exited: shut it down through its API.
            dead = subprocess.Popen([sys.executable, "-c", "pass"])
            dead.wait()
            owner_file.write_text(str(dead.pid), encoding="utf-8")
            self.assertEqual(relaunched.reap_orphans(), 1)
            process.wait(timeout=60)
        finally:
            crashed.stop()
        self.assertEqual(list(home.joinpath("runtime").glob("jpserver-*.json")), [])


class AlwaysLocalTrainingTests(TemporaryHome):
    def test_local_provider_exists_in_every_platform_mode(self) -> None:
        from app.context import AppContext
        from app.core.config import AppConfig

        for mode in ("local", "hybrid", "remote"):
            config = AppConfig.from_dict({"platform_mode": mode, "workspace": str(self.root / mode)})
            context = AppContext.build(config)
            try:
                self.assertIsNotNone(context.local_provider)
                self.assertTrue(context.local_allowed())
                self.assertIs(context.provider("local"), context.local_provider)
            finally:
                context.shutdown()

    def test_remote_jobs_are_refused_when_training_is_local_only(self) -> None:
        from app.context import AppContext
        from app.core.config import AppConfig
        from app.services.projects import ProjectError

        server = {"id": "lab", "name": "Lab", "base_url": "https://ml.example.test"}
        local = AppContext.build(
            AppConfig.from_dict({"platform_mode": "local", "workspace": str(self.root / "l"), "servers": [server]})
        )
        hybrid = AppContext.build(
            AppConfig.from_dict({"platform_mode": "hybrid", "workspace": str(self.root / "h"), "servers": [server]})
        )
        try:
            with self.assertRaises(ProjectError):
                local.provider("remote", "lab")  # e.g. Retry on a job that once ran remotely
            self.assertEqual(hybrid.provider("remote", "lab").server.id, "lab")
        finally:
            local.shutdown()
            hybrid.shutdown()


if __name__ == "__main__":
    unittest.main()

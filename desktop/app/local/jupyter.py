"""A private, local Jupyter server for the Academy and project notebooks.

The desktop app ships its own Jupyter Notebook server, so notebooks run on this
computer without JupyterHub, Docker or a separately installed Jupyter:

* the server is a child process bound to ``127.0.0.1`` on a free port, protected
  by a random token that travels in the environment, never on the command line
  or in a URL: the embedded view sends it as an ``Authorization`` header, and the
  system browser opens a private redirect file (:meth:`LocalJupyter.browser_launcher`);
* its config, data, runtime and settings directories live under the desktop's
  own data directory, so a global Jupyter install or its extensions cannot
  change what the app runs, and the app never changes theirs;
* it serves ``<workspace>/notebooks``, where the bundled course notebooks are
  copied once and never overwritten, so a learner's edits survive updates;
* kernels run the same interpreter as the app: the virtual environment in a
  source checkout, or the packaged executable itself (see ``app.jupyter_entry``).

Nothing here imports Qt. The Academy page drives it with a timer, and
``AppContext.shutdown`` stops it when the application quits.
"""

from __future__ import annotations

import html
import json
import logging
import os
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import IO
from urllib.parse import quote

from app.core.paths import app_data_dir, bundled_root, ensure_dir, is_within, log_dir

SERVER_FLAG = "--furina-jupyter-server"
LOOPBACK = "127.0.0.1"
# <runtime dir>/furina-owner-<server pid> holds the PID of the desktop that started it.
OWNER_PREFIX = "furina-owner-"
# The 0600 page the system browser opens; it forwards to the tokenized URL.
LAUNCHER_NAME = "furina-open.html"
# Template folders that are tooling, not course material (the student image skips them too).
SKIPPED_TEMPLATE_PARTS = {"tools", "__pycache__", ".ipynb_checkpoints"}
SKIPPED_TEMPLATE_FILES = {"README.md", ".dockerignore"}
NEWS_SETTINGS = {"checkForUpdates": False, "fetchNews": "false"}


class JupyterError(RuntimeError):
    """The local Jupyter server could not be prepared, started or reached."""


@dataclass(frozen=True)
class ServerInfo:
    """A running server, read from the ``jpserver-<pid>.json`` it writes."""

    port: int
    base_url: str
    token: str
    root_dir: Path
    pid: int

    @property
    def origin(self) -> str:
        return f"http://{LOOPBACK}:{self.port}"

    @property
    def root_url(self) -> str:
        return f"{self.origin}{self.base_url}"


def jupyter_available() -> bool:
    """True when the Notebook server and the IPython kernel can be imported."""
    try:
        return all(find_spec(name) is not None for name in ("notebook", "jupyter_server", "ipykernel"))
    except (ImportError, ValueError):
        return False


def templates_root() -> Path | None:
    """The course notebooks shipped with the app (packaged) or the checkout."""
    candidates: list[Path] = []
    frozen = bundled_root()
    if frozen is not None:
        candidates.append(frozen / "notebooks")
    candidates.append(Path(__file__).resolve().parents[3] / "notebooks")
    return next((path for path in candidates if path.is_dir()), None)


def copy_templates(source: Path, target: Path) -> int:
    """Copy course files the workspace does not have yet; never overwrite one.

    Returns how many files were copied. Deleting a notebook from the workspace
    brings the original back the next time the server starts.
    """
    copied = 0
    ensure_dir(target)
    for template in sorted(source.rglob("*")):
        relative = template.relative_to(source)
        if template.is_dir() or SKIPPED_TEMPLATE_PARTS & set(relative.parts):
            continue
        if len(relative.parts) == 1 and relative.name in SKIPPED_TEMPLATE_FILES:
            continue
        destination = target / relative
        if destination.exists() or not is_within(destination, target):
            continue
        ensure_dir(destination.parent)
        shutil.copyfile(template, destination)
        copied += 1
    return copied


def _private_dir(path: Path) -> Path:
    ensure_dir(path)
    try:
        path.chmod(stat.S_IRWXU)
    except OSError:  # pragma: no cover - e.g. a filesystem without POSIX modes
        pass
    return path


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        try:
            import psutil

            return psutil.pid_exists(pid)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class LocalJupyter:
    """Starts, finds and stops the desktop's private Jupyter server."""

    def __init__(self, workspace: Path, *, home: Path | None = None) -> None:
        self.workspace = Path(workspace).expanduser()
        self.home = Path(home) if home else app_data_dir() / "jupyter"
        self.root_dir = self.workspace / "notebooks"
        self._process: subprocess.Popen | None = None
        self._token = ""
        self._info: ServerInfo | None = None
        self._log_handle: IO[bytes] | None = None
        self.log_path = log_dir() / "jupyter.log"

    # -- directories ---------------------------------------------------------
    @property
    def config_dir(self) -> Path:
        return self.home / "config"

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def runtime_dir(self) -> Path:
        return self.home / "runtime"

    @property
    def settings_dir(self) -> Path:
        return self.home / "lab-settings"

    def prepare(self) -> int:
        """Create the private directories and kernelspecs and copy templates."""
        for directory in (self.home, self.config_dir, self.data_dir, self.runtime_dir, self.settings_dir):
            _private_dir(directory)
        ensure_dir(self.home / "lab-workspaces")
        self._write_kernelspecs()
        self._write_lab_settings()
        ensure_dir(self.root_dir)
        source = templates_root()
        return copy_templates(source, self.root_dir) if source is not None else 0

    def kernel_argv(self) -> list[str]:
        # From a checkout this is the virtual environment's Python; in a packaged
        # build it is the app executable, which app.jupyter_entry turns into a kernel.
        return [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]

    def _write_kernelspecs(self) -> None:
        # Course notebooks declare the kernel "python"; register it (and python3)
        # explicitly so they open without a "select kernel" prompt.
        spec = {
            "argv": self.kernel_argv(),
            "display_name": "Python 3 (Furina-ML)",
            "language": "python",
            "metadata": {"debugger": True},
        }
        for name in ("python", "python3"):
            directory = ensure_dir(self.data_dir / "kernels" / name)
            (directory / "kernel.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")

    def _write_lab_settings(self) -> None:
        # Offline by design: no news feed and no update check in the notebook UI.
        directory = ensure_dir(self.settings_dir / "@jupyterlab" / "apputils-extension")
        (directory / "notification.jupyterlab-settings").write_text(
            json.dumps(NEWS_SETTINGS), encoding="utf-8"
        )

    # -- command -------------------------------------------------------------
    def server_command(self) -> list[str]:
        if getattr(sys, "frozen", False):
            launcher = [sys.executable, SERVER_FLAG]
        else:
            launcher = [sys.executable, "-m", "notebook"]
        return launcher + [
            "--no-browser",
            f"--ServerApp.ip={LOOPBACK}",
            "--ServerApp.port=0",
            "--ServerApp.port_retries=0",
            "--ServerApp.allow_remote_access=False",
            "--ServerApp.terminals_enabled=False",
            # The token is in the environment; keep it out of the printed URLs and the log.
            "--ServerApp.custom_display_url=http://127.0.0.1 (managed by Furina-ML Desktop)",
            f"--ServerApp.root_dir={self.root_dir}",
            "--KernelSpecManager.ensure_native_kernel=False",
        ]

    def server_env(self, token: str) -> dict[str, str]:
        env = dict(os.environ)
        # A Jupyter config from elsewhere must not leak in.
        for key in ("JUPYTER_PATH", "JUPYTER_CONFIG_PATH", "JUPYTERLAB_DIR", "PYTHONSTARTUP"):
            env.pop(key, None)
        jupyter_path = [str(self.data_dir)]
        frozen = bundled_root()
        if frozen is not None:
            share = frozen / "share" / "jupyter"
            jupyter_path.append(str(share))
            env["JUPYTERLAB_DIR"] = str(share / "lab")
        env.update(
            {
                "JUPYTER_TOKEN": token,
                "JUPYTER_CONFIG_DIR": str(self.config_dir),
                "JUPYTER_DATA_DIR": str(self.data_dir),
                "JUPYTER_RUNTIME_DIR": str(self.runtime_dir),
                "JUPYTER_PATH": os.pathsep.join(jupyter_path),
                "JUPYTERLAB_SETTINGS_DIR": str(self.settings_dir),
                "JUPYTERLAB_WORKSPACES_DIR": str(self.home / "lab-workspaces"),
                "JUPYTER_PLATFORM_DIRS": "1",
                "PYDEVD_DISABLE_FILE_VALIDATION": "1",
                "MPLBACKEND": "module://matplotlib_inline.backend_inline",
            }
        )
        return env

    # -- lifecycle -----------------------------------------------------------
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def info(self) -> ServerInfo | None:
        return self._info if self.is_running() else None

    def start(self) -> None:
        """Launch the server if it is not running. Returns at once; poll :meth:`poll_ready`."""
        if self.is_running():
            return
        if not jupyter_available():
            raise JupyterError(
                "The bundled Jupyter server is missing from this installation. Reinstall "
                "Furina-ML Desktop, or install desktop/requirements.txt in a source checkout."
            )
        self.prepare()
        self.reap_orphans()
        self.cleanup_stale()
        self._token = secrets.token_urlsafe(32)
        self._info = None
        ensure_dir(self.log_path.parent)
        self._close_log()
        self._log_handle = self.log_path.open("wb")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
        try:
            self._process = subprocess.Popen(  # noqa: S603 - argument list, no shell
                self.server_command(),
                env=self.server_env(self._token),
                cwd=str(self.root_dir),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._close_log()
            raise JupyterError(f"The local Jupyter server could not start: {exc}") from exc
        # Record which desktop process owns this server, so a later launch can tell a
        # server orphaned by a crash from one another running instance still uses.
        try:
            self._owner_file(self._process.pid).write_text(str(os.getpid()), encoding="utf-8")
        except OSError:
            pass

    def poll_ready(self) -> ServerInfo | None:
        """The server's details once it answers, None while it is still starting.

        Raises JupyterError when the process has exited.
        """
        if self._process is None:
            return None
        if self._process.poll() is not None:
            code = self._process.returncode
            self._process = None
            self._close_log()
            raise JupyterError(
                f"The local Jupyter server stopped (exit code {code}). Details are in {self.log_path}."
            )
        if self._info is None:
            self._info = self._read_server_file(self._process.pid)
            if self._info is None:
                return None
        return self._info if self._status_ok(self._info) else None

    def wait_ready(self, timeout: float = 60.0) -> ServerInfo:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            info = self.poll_ready()
            if info is not None:
                return info
            time.sleep(0.2)
        raise JupyterError(f"The local Jupyter server did not answer within {timeout:.0f} seconds.")

    def _read_server_file(self, pid: int) -> ServerInfo | None:
        path = self.runtime_dir / f"jpserver-{pid}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        try:
            return ServerInfo(
                port=int(data["port"]),
                base_url=str(data.get("base_url") or "/"),
                token=str(data.get("token") or self._token),
                root_dir=Path(str(data.get("root_dir") or self.root_dir)),
                pid=int(data.get("pid") or pid),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _request(self, info: ServerInfo, path: str, *, method: str = "GET", timeout: float = 2.0) -> int:
        request = urllib.request.Request(
            f"{info.root_url}{path}",
            method=method,
            headers={"Authorization": f"token {info.token}"},
            data=b"" if method == "POST" else None,
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback only
            return int(response.status)

    def _status_ok(self, info: ServerInfo) -> bool:
        try:
            return self._request(info, "api/status", timeout=1.0) == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def stop(self, timeout: float = 8.0) -> None:
        """Shut the server and its kernels down: politely first, then by force."""
        process, info = self._process, self._info
        self._process, self._info = None, None
        if process is None:
            self._close_log()
            return
        if process.poll() is None and info is not None:
            try:
                self._request(info, "api/shutdown", method="POST", timeout=3.0)
            except (urllib.error.URLError, OSError, ValueError):
                pass
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
        if process.poll() is None:
            if sys.platform.startswith("win"):
                process.terminate()
            else:
                process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._close_log()
        self.cleanup_stale()
        try:
            (self.runtime_dir / LAUNCHER_NAME).unlink()
        except OSError:
            pass

    def _owner_file(self, server_pid: int) -> Path:
        return self.runtime_dir / f"{OWNER_PREFIX}{server_pid}"

    def reap_orphans(self) -> int:
        """Shut down servers left running by a desktop process that has since died.

        A crash or force-quit skips :meth:`stop`, and the server and its kernels
        keep running. Only servers whose recorded owner process is gone are shut
        down, so a second running instance keeps its server. The shutdown goes
        through the server's token-authenticated API, never a signal to a PID the
        OS may have reused. Returns how many servers were asked to shut down.
        """
        reaped = 0
        if not self.runtime_dir.is_dir():
            return reaped
        current = self._process.pid if self.is_running() and self._process else -1
        for path in self.runtime_dir.glob("jpserver-*.json"):
            digits = path.stem.removeprefix("jpserver-")
            if not digits.isdigit():
                continue
            pid = int(digits)
            if pid == current or not _pid_alive(pid):
                continue
            try:
                owner = int(self._owner_file(pid).read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue  # not started by this desktop version; leave it alone
            if owner == os.getpid() or _pid_alive(owner):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                info = ServerInfo(
                    port=int(data["port"]),
                    base_url=str(data.get("base_url") or "/"),
                    token=str(data["token"]),
                    root_dir=Path(str(data.get("root_dir") or self.root_dir)),
                    pid=pid,
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if not info.token or not self._status_ok(info):
                continue
            try:
                self._request(info, "api/shutdown", method="POST", timeout=3.0)
            except (urllib.error.URLError, OSError, ValueError):
                continue
            logging.getLogger("furina.jupyter").info(
                "Shut down a local Jupyter server (pid %s) left running by an earlier session.", pid
            )
            reaped += 1
        return reaped

    def cleanup_stale(self) -> int:
        """Remove server files left behind by a server that is no longer alive."""
        removed = 0
        if not self.runtime_dir.is_dir():
            return removed
        current = self._process.pid if self.is_running() and self._process else -1
        for path in [*self.runtime_dir.glob("jpserver-*"), *self.runtime_dir.glob(f"{OWNER_PREFIX}*")]:
            stem = path.name.split(".")[0]
            digits = stem.removeprefix("jpserver-").removeprefix(OWNER_PREFIX).split("-")[0]
            pid = int(digits) if digits.isdigit() else -1
            if pid == current or _pid_alive(pid):
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    # -- self-test -----------------------------------------------------------
    def execute(self, info: ServerInfo, code: str, *, timeout: float = 120.0) -> str:
        """Run code in a fresh kernel through the server and return its output.

        Used by the smoke test and Diagnostics to prove the whole path works:
        the server starts a kernel from its kernelspec, the kernel connects, and
        a cell executes. The kernel is shut down afterwards.
        """
        import asyncio

        return asyncio.run(self._execute(info, code, timeout))

    async def _execute(self, info: ServerInfo, code: str, timeout: float) -> str:
        import asyncio
        import uuid

        from tornado.httpclient import HTTPRequest
        from tornado.websocket import websocket_connect

        headers = {"Authorization": f"token {info.token}", "Content-Type": "application/json"}

        def rest(path: str, method: str, body: dict | None = None) -> dict:
            request = urllib.request.Request(
                f"{info.root_url}{path}",
                method=method,
                headers=headers,
                data=json.dumps(body).encode() if body is not None else None,
            )
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - loopback only
                payload = response.read()
            return json.loads(payload) if payload else {}

        kernel = rest("api/kernels", "POST", {"name": "python"})
        kernel_id = kernel["id"]
        try:
            ws_url = f"ws://{LOOPBACK}:{info.port}{info.base_url}api/kernels/{kernel_id}/channels"
            connection = await websocket_connect(HTTPRequest(ws_url, headers=headers, connect_timeout=30))
            msg_id = uuid.uuid4().hex
            connection.write_message(
                json.dumps(
                    {
                        "header": {
                            "msg_id": msg_id,
                            "username": "furina",
                            "session": uuid.uuid4().hex,
                            "msg_type": "execute_request",
                            "version": "5.3",
                        },
                        "parent_header": {},
                        "metadata": {},
                        "content": {"code": code, "silent": False, "store_history": False},
                        "channel": "shell",
                    }
                )
            )
            output: list[str] = []
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(connection.read_message(), deadline - time.monotonic())
                if raw is None:
                    raise JupyterError("The kernel connection closed before the cell finished.")
                message = json.loads(raw)
                if message.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                kind, content = message.get("msg_type"), message.get("content", {})
                if kind == "stream":
                    output.append(str(content.get("text", "")))
                elif kind in ("execute_result", "display_data"):
                    output.append(str(content.get("data", {}).get("text/plain", "")))
                elif kind == "error":
                    raise JupyterError(f"{content.get('ename')}: {content.get('evalue')}")
                elif kind == "status" and content.get("execution_state") == "idle":
                    connection.close()
                    return "".join(output)
            raise JupyterError(f"The cell did not finish within {timeout:.0f} seconds.")
        except asyncio.TimeoutError as exc:
            raise JupyterError(f"The cell did not finish within {timeout:.0f} seconds.") from exc
        finally:
            try:
                rest(f"api/kernels/{kernel_id}", "DELETE")
            except (urllib.error.URLError, OSError, ValueError):
                pass

    # -- URLs ----------------------------------------------------------------
    def relative_path(self, notebook: Path) -> str:
        path = Path(notebook)
        if not is_within(path, self.root_dir):
            raise JupyterError(f"{path} is not inside the notebooks workspace {self.root_dir}.")
        return path.resolve().relative_to(self.root_dir.resolve()).as_posix()

    def notebook_url(self, info: ServerInfo, notebook: Path) -> str:
        """The notebook's URL without credentials; see :meth:`browser_launcher`."""
        return f"{info.root_url}notebooks/{quote(self.relative_path(notebook))}"

    def tree_url(self, info: ServerInfo) -> str:
        return f"{info.root_url}tree"

    def browser_launcher(self, info: ServerInfo, url: str) -> Path:
        """A private page that forwards the system browser to ``url`` with the token.

        A tokenized URL handed to the browser would show up in its command line,
        which other users of the computer can list. Like Jupyter's own
        ``use_redirect_file``, the browser opens this 0600 file in the 0700 runtime
        directory instead, and the file carries the token.
        """
        if not url.startswith(info.root_url):
            raise JupyterError(f"{url} is not on the local Jupyter server.")
        target = f"{url}{'&' if '?' in url else '?'}token={quote(info.token)}"
        script_target = json.dumps(target).replace("<", "\\u003c")
        page = (
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">\n"
            f'<meta http-equiv="refresh" content="0;url={html.escape(target, quote=True)}">\n'
            "<title>Opening Jupyter</title></head>\n"
            f"<body><script>window.location.replace({script_target});</script>\n"
            f'<p><a href="{html.escape(target, quote=True)}">Open the notebook</a></p></body></html>\n'
        )
        ensure_dir(self.runtime_dir)
        path = self.runtime_dir / LAUNCHER_NAME
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(descriptor, 0o600)
            os.write(descriptor, page.encode("utf-8"))
        finally:
            os.close(descriptor)
        return path

    def workspace_copy(self, template: Path) -> Path:
        """The learner's own copy of a bundled notebook, copied on first use."""
        source = templates_root()
        if source is None or not is_within(template, source):
            return Path(template)
        destination = self.root_dir / Path(template).resolve().relative_to(source.resolve())
        if not destination.exists():
            ensure_dir(destination.parent)
            shutil.copyfile(template, destination)
        return destination

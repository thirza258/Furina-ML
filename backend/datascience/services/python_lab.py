"""Restricted execution for the Data Science Python Lab.

Arbitrary Python is dangerous. This module uses three layers:

1. **Static validation** — an AST walk accepts only a small import allowlist,
   refuses dunder attribute access and refuses ``open``/``eval``/``exec`` and
   friends. This is a filter against accidents and obvious abuse, not a
   proof of safety.
2. **OS sandbox** — when ``bubblewrap`` is available the child runs with a
   private PID/IPC/network/user namespace, a read-only system image, a
   writable temporary work directory, and no environment except PATH, HOME
   and the dataset path. Dataset bytes are copied into the work directory.
   When bubblewrap is absent, execution is refused unless the operator has
   explicitly opted into a reduced sandbox with
   ``FURINA_ALLOW_UNSANDBOXED_PYTHON=1``.
3. **Resource limits** — CPU time, address-space, file-size and open-file
   limits in the child, plus a wall-clock timeout in the parent.

The result reports which sandbox ran, so a deployment cannot silently claim
isolation it did not have.
"""

from __future__ import annotations

import ast
import base64
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

MAX_CODE_CHARS = 100_000
MAX_OUTPUT_CHARS = 200_000
MAX_FIGURES = 4
DEFAULT_TIMEOUT = 20
DEFAULT_MEMORY_MB = 1024

ALLOWED_IMPORTS = {
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "plotly",
    "statsmodels",
    "networkx",
    "math",
    "statistics",
    "json",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "re",
    "random",
    "decimal",
    "fractions",
    "textwrap",
}
DENIED_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "ssl",
    "http",
    "urllib",
    "requests",
    "ftplib",
    "smtplib",
    "telnetlib",
    "ctypes",
    "multiprocessing",
    "threading",
    "asyncio",
    "importlib",
    "pickle",
    "marshal",
    "shelve",
    "pathlib",
    "shutil",
    "tempfile",
    "webbrowser",
    "pty",
    "resource",
    "signal",
    "site",
    "sysconfig",
    "platform",
    "builtins",
}
DENIED_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
}


class PythonLabError(ValueError):
    """A user-correctable Python Lab problem."""


class _Validator(ast.NodeVisitor):
    def __init__(self) -> None:
        self.problems: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in DENIED_IMPORTS:
                self.problems.append(f"Importing '{alias.name}' is not allowed in the Python Lab.")
            elif root not in ALLOWED_IMPORTS:
                self.problems.append(
                    f"Importing '{alias.name}' is not allowed. Allowed: {', '.join(sorted(ALLOWED_IMPORTS))}."
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.problems.append("Relative imports are not allowed.")
        root = (node.module or "").split(".")[0]
        if root in DENIED_IMPORTS:
            self.problems.append(f"Importing from '{node.module}' is not allowed.")
        elif root not in ALLOWED_IMPORTS:
            self.problems.append(
                f"Importing from '{node.module}' is not allowed. Allowed: {', '.join(sorted(ALLOWED_IMPORTS))}."
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in DENIED_NAMES:
            self.problems.append(f"Using '{node.id}' is not allowed in the Python Lab.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__"):
            self.problems.append("Accessing dunder attributes is not allowed.")
        if node.attr in {"system", "popen", "spawn", "fork", "execv", "execve", "kill", "remove", "unlink", "rmdir"}:
            self.problems.append(f"Accessing '.{node.attr}' is not allowed.")
        self.generic_visit(node)


def validate_code(code: str) -> None:
    """Raise :class:`PythonLabError` when the code violates the lab rules."""
    if not code.strip():
        raise PythonLabError("Write some Python code first.")
    if len(code) > MAX_CODE_CHARS:
        raise PythonLabError(f"Code is limited to {MAX_CODE_CHARS:,} characters.")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise PythonLabError(f"Syntax error on line {exc.lineno}: {exc.msg}.") from None
    validator = _Validator()
    validator.visit(tree)
    if validator.problems:
        # De-duplicate while preserving order.
        problems = list(dict.fromkeys(validator.problems))
        raise PythonLabError(" ".join(problems[:5]))


_WRAPPER = r"""
import ast, base64, io, json, os, resource, sys, traceback

MEMORY = {memory_mb} * 1024 * 1024
try:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
except (ValueError, OSError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_seconds}, {cpu_seconds}))
except (ValueError, OSError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
except (ValueError, OSError):
    pass

# Network is disabled by replacing the socket constructors after the trusted
# libraries have imported their own modules. A user import of socket/urllib is
# already refused by the static validator, and any library that later tries to
# open a connection reaches the raising stubs below.
import socket
class _BlockedSocket:
    def __init__(self, *args, **kwargs):
        raise OSError('Network access is disabled in the Python Lab.')
def _blocked_network(*args, **kwargs):
    raise OSError('Network access is disabled in the Python Lab.')
socket.socket = _BlockedSocket
socket.create_connection = _blocked_network
socket.socketpair = _blocked_network
socket.getaddrinfo = _blocked_network

import matplotlib
matplotlib.use('Agg')

code = open('/work/code.py', encoding='utf-8').read()
dataset_path = os.environ.get('DATASET_PATH') or ''
stdout, stderr = io.StringIO(), io.StringIO()
old_stdout, old_stderr = sys.stdout, sys.stderr
namespace = {{'__name__': '__main__', '__builtins__': __builtins__}}
result = {{'stdout': '', 'stderr': '', 'result': None, 'error': None, 'figures': [], 'dataset_loaded': False}}
try:
    if dataset_path and os.path.exists(dataset_path):
        import pandas as pd
        namespace['df'] = pd.read_csv(dataset_path)
        result['dataset_loaded'] = True
    sys.stdout, sys.stderr = stdout, stderr
    tree = ast.parse(code, mode='exec')
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        head = ast.Module(body=tree.body[:-1], type_ignores=[])
        exec(compile(head, '<lab>', 'exec'), namespace)
        value = eval(compile(ast.Expression(tree.body[-1].value), '<lab>', 'eval'), namespace)
        if value is not None:
            result['result'] = repr(value)[:20000]
    else:
        exec(compile(tree, '<lab>', 'exec'), namespace)
except Exception as exc:
    result['error'] = ''.join(traceback.format_exception_only(type(exc), exc)).strip()[:20000]
finally:
    sys.stdout, sys.stderr = old_stdout, old_stderr
result['stdout'] = stdout.getvalue()[:{output_chars}]
result['stderr'] = stderr.getvalue()[:{output_chars}]

try:
    import matplotlib.pyplot as plt
    for number in plt.get_fignums()[:{max_figures}]:
        figure = plt.figure(number)
        buffer = io.BytesIO()
        figure.savefig(buffer, format='png', dpi=110, bbox_inches='tight', facecolor='#FAF9F6')
        result['figures'].append('data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'))
        plt.close(figure)
except Exception:
    pass

with open('/work/result.json', 'w', encoding='utf-8') as handle:
    json.dump(result, handle)
"""


def _bubblewrap_path() -> str | None:
    return shutil.which("bwrap")


def _build_bwrap(command: list[str], workdir: str) -> list[str] | None:
    bwrap = _bubblewrap_path()
    if not bwrap:
        return None
    real_prefix = os.path.realpath(sys.prefix)
    args = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--tmpfs", "/tmp",
        "--dev", "/dev",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--bind", workdir, "/work",
        "--chdir", "/work",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/work",
        "--setenv", "MPLBACKEND", "Agg",
        "--setenv", "MPLCONFIGDIR", "/work/.matplotlib",
        # The official Python image finds libpython through a relative RPATH.
        # Inside the sandbox's bind-mounted /usr that RPATH is not enough, so
        # point the loader at the interpreter prefix's own lib directory.
        "--setenv", "LD_LIBRARY_PATH", f"{real_prefix}/lib:{real_prefix}/lib64",
        "--setenv", "DATASET_PATH", "/work/dataset.csv",
    ]
    for path in ("/lib", "/lib64", "/etc/ld.so.cache", "/etc/fonts", "/usr/share/fonts"):
        if os.path.exists(path):
            args.extend(["--ro-bind", path, path])
    # A pyenv/venv interpreter lives outside /usr; bind its prefix read-only.
    if not real_prefix.startswith("/usr"):
        args.extend(["--ro-bind", real_prefix, real_prefix])
    # The interpreter itself may be a symlink into a versioned prefix.
    executable = os.path.realpath(sys.executable)
    if not executable.startswith("/usr") and not executable.startswith(real_prefix):
        args.extend(["--ro-bind", executable, executable])
    args.extend(["--", *command])
    return args


@functools.lru_cache(maxsize=1)
def _bubblewrap_operational() -> bool:
    """Probe whether bubblewrap can actually create its namespaces here.

    A binary on PATH is not enough: containers often block unprivileged user
    namespaces. The probe runs one trivial child through the same command
    builder the real execution uses.
    """
    if not _bubblewrap_path():
        return False
    workdir = tempfile.mkdtemp(prefix="furina-lab-probe-")
    try:
        command = _build_bwrap([sys.executable, "-I", "-c", "pass"], workdir)
        if command is None:
            return False
        probe = subprocess.run(
            command,
            cwd=workdir,
            env={"PATH": "/usr/bin:/bin", "HOME": workdir, "MPLBACKEND": "Agg"},
            capture_output=True,
            timeout=10,
            start_new_session=True,
            check=False,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def available_sandbox() -> str:
    if _bubblewrap_operational():
        return "bubblewrap"
    if os.getenv("FURINA_ALLOW_UNSANDBOXED_PYTHON") == "1":
        return "reduced"
    return "unavailable"


def execute_python(
    code: str,
    *,
    dataset_path: str | None = None,
    timeout: int | None = None,
    memory_mb: int = DEFAULT_MEMORY_MB,
) -> dict:
    """Run code in the sandbox and return stdout, stderr, values and figures."""
    validate_code(code)
    sandbox = available_sandbox()
    if sandbox == "unavailable":
        raise PythonLabError(
            "The Python Lab sandbox is unavailable on this server. Use the notebook server "
            "or the in-browser JupyterLite notebook instead, or ask the operator to install "
            "bubblewrap. Server-side code execution is refused without isolation."
        )
    timeout = max(1, min(int(timeout or os.getenv("FURINA_PYTHON_LAB_TIMEOUT") or DEFAULT_TIMEOUT), 120))
    workdir = tempfile.mkdtemp(prefix="furina-lab-")
    try:
        with open(os.path.join(workdir, "code.py"), "w", encoding="utf-8") as handle:
            handle.write(code)
        dataset_copy = None
        if dataset_path and os.path.exists(dataset_path):
            dataset_copy = os.path.join(workdir, "dataset.csv")
            shutil.copyfile(dataset_path, dataset_copy)
        wrapper = _WRAPPER.format(
            memory_mb=memory_mb,
            cpu_seconds=timeout,
            output_chars=MAX_OUTPUT_CHARS,
            max_figures=MAX_FIGURES,
        )
        command = [sys.executable, "-I", "-c", wrapper]
        bwrap_command = _build_bwrap(command, workdir) if sandbox == "bubblewrap" else None
        full_command = bwrap_command or command
        environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": workdir,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": os.path.join(workdir, ".matplotlib"),
            "DATASET_PATH": dataset_copy or "",
            "PYTHONHASHSEED": "0",
        }
        try:
            process = subprocess.run(
                full_command,
                cwd=workdir,
                env=environment,
                capture_output=True,
                timeout=timeout,
                start_new_session=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "timeout",
                "sandbox": sandbox,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": f"Execution exceeded the {timeout}-second limit and was stopped.",
                "figures": [],
                "dataset_loaded": False,
            }
        result_path = os.path.join(workdir, "result.json")
        if not os.path.exists(result_path):
            detail = process.stderr.decode("utf-8", errors="replace")[-4000:] if process.stderr else ""
            raise PythonLabError(
                "The sandbox did not produce a result. " + (detail.strip() or "The process exited early.")
            )
        with open(result_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["status"] = "completed" if not payload.get("error") else "failed"
        payload["sandbox"] = sandbox
        payload["duration_limit_seconds"] = timeout
        payload.setdefault("stdout", "")
        payload.setdefault("stderr", "")
        payload.setdefault("figures", [])
        return payload
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def notebook_code(notebook: dict) -> str:
    """Extract code cells from an nbformat notebook as one script."""
    cells = notebook.get("cells") or []
    blocks = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source") or ""
        if isinstance(source, list):
            source = "".join(source)
        if source.strip() and not source.lstrip().startswith("%"):
            blocks.append(source)
    return "\n\n".join(blocks)


def empty_notebook(title: str = "Untitled analysis") -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", "\n", "A dataset is available as the DataFrame `df`.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "df.head()\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
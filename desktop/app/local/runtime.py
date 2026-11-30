"""Runtime discovery and diagnostics.

Checks are cheap and non-fatal: a missing PyTorch install is reported with an
actionable fix, not raised. Heavy imports (torch) only happen when a caller
asks for the full CUDA check, which the diagnostics worker does off the UI
thread.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable

from app.core import shared
from app.core.paths import is_within
from app.local.gpu import detect_gpus

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_ERROR = "error"


@dataclass
class RuntimeCheck:
    key: str
    label: str
    status: str
    detail: str
    fix: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
            "fix": self.fix,
        }


def package_version(name: str) -> str | None:
    # The import name and the distribution name differ for scikit-learn.
    distribution = {"sklearn": "scikit-learn", "pil": "pillow"}.get(name, name)
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - metadata can be broken in odd installs
        return None


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def python_check() -> RuntimeCheck:
    current = sys.version_info
    detail = f"Python {current.major}.{current.minor}.{current.micro} ({platform.architecture()[0]})"
    if current < (3, 10):
        return RuntimeCheck(
            "python",
            "Python",
            STATUS_ERROR,
            detail,
            "Install Python 3.10 or newer, or use the packaged Furina-ML Desktop build.",
        )
    return RuntimeCheck("python", "Python", STATUS_OK, detail)


def package_check(
    module: str, label: str, *, required: bool, install: str
) -> RuntimeCheck:
    found_version = package_version(module)
    if found_version:
        return RuntimeCheck(module, label, STATUS_OK, found_version)
    if not has_module(module):
        return RuntimeCheck(
            module,
            label,
            STATUS_ERROR if required else STATUS_WARN,
            "Not installed",
            install,
        )
    return RuntimeCheck(module, label, STATUS_WARN, "Installed, version unknown", "")


def webengine_check() -> RuntimeCheck:
    if has_module("PyQt6.QtWebEngineWidgets"):
        found = package_version("PyQt6-WebEngine")
        return RuntimeCheck(
            "webengine", "Embedded notebook view", STATUS_OK, f"Qt WebEngine {found}" if found else "Qt WebEngine"
        )
    return RuntimeCheck(
        "webengine",
        "Embedded notebook view",
        STATUS_WARN,
        "Qt WebEngine is not installed; notebooks open in the system browser instead.",
        "pip install -r desktop/requirements.txt",
    )


def core_check() -> RuntimeCheck:
    root = shared.ensure_shared_core_on_path()
    if shared.shared_core_available():
        origin = shared.backend_root()
        detail = str(origin) if origin else "bundled with the desktop app"
        return RuntimeCheck("furina_core", "Furina Core", STATUS_OK, detail)
    return RuntimeCheck(
        "furina_core",
        "Furina Core",
        STATUS_ERROR,
        "The shared core.ml package could not be found.",
        "Reinstall Furina-ML Desktop, or run from a checkout with backend/requirements.txt installed.",
    )


def gpu_checks(*, full: bool = False) -> list[RuntimeCheck]:
    gpus = detect_gpus()
    checks: list[RuntimeCheck] = []
    if not gpus:
        checks.append(
            RuntimeCheck(
                "gpu",
                "NVIDIA GPU",
                STATUS_WARN,
                "No NVIDIA GPU was detected through nvidia-smi.",
                "Training with the desktop's scikit-learn engine still works on CPU. "
                "NVIDIA GPUs are used by remote servers and optional deep-learning runtimes.",
            )
        )
    else:
        for gpu in gpus:
            checks.append(
                RuntimeCheck(
                    "gpu",
                    f"GPU {gpu.index}",
                    STATUS_OK,
                    f"{gpu.name} · {gpu.memory_total_mb / 1024:.1f} GB · driver {gpu.driver_version or 'unknown'}",
                )
            )
    torch_version = package_version("torch")
    if torch_version:
        detail = f"PyTorch {torch_version}"
        status = STATUS_OK
        fix = ""
        if full:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    detail += f" · CUDA {torch.version.cuda or 'unknown'}"
                else:
                    status = STATUS_WARN
                    detail += " · CUDA not available"
                    fix = (
                        "Install a CUDA-enabled PyTorch build inside the Furina runtime "
                        "environment. Driver installation is never automatic."
                    )
            except Exception as exc:  # noqa: BLE001
                status = STATUS_WARN
                detail += f" · could not initialize ({type(exc).__name__})"
        checks.append(RuntimeCheck("torch", "PyTorch", status, detail, fix))
    else:
        checks.append(
            RuntimeCheck(
                "torch",
                "PyTorch",
                STATUS_WARN,
                "Not installed (optional)"
                + (f" · CUDA driver {detect_cuda_driver()}" if detect_cuda_driver() else ""),
                "The built-in trainer uses scikit-learn and does not need PyTorch. "
                "Install a CUDA-enabled build inside an isolated environment for deep-learning workflows.",
            )
        )
    return checks


def detect_cuda_driver() -> str:
    from app.local.gpu import cuda_driver_version

    return cuda_driver_version()


def storage_check(paths: list[Path]) -> RuntimeCheck:
    problems: list[str] = []
    for path in paths:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".furina-write-test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            problems.append(f"{path}: {exc}")
    if problems:
        return RuntimeCheck(
            "storage",
            "Storage",
            STATUS_ERROR,
            "; ".join(problems),
            "Choose a writable workspace and cache directory in Settings.",
        )
    return RuntimeCheck("storage", "Storage", STATUS_OK, f"{len(paths)} writable location(s)")


def environment_check() -> RuntimeCheck:
    isolated = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    detail = sys.prefix
    if getattr(sys, "frozen", False):
        return RuntimeCheck(
            "environment",
            "Environment",
            STATUS_OK,
            f"Packaged application · {sys.prefix}",
        )
    if isolated:
        return RuntimeCheck("environment", "Environment", STATUS_OK, f"Isolated virtual environment · {detail}")
    return RuntimeCheck(
        "environment",
        "Environment",
        STATUS_WARN,
        f"Using the interpreter's global site-packages · {detail}",
        "Use a dedicated virtual environment (for example the desktop runtime) so "
        "project dependencies do not conflict with the system Python.",
    )


def run_checks(
    workspace: Path,
    *,
    full: bool = False,
    extra: Callable[[], list[RuntimeCheck]] | None = None,
) -> list[RuntimeCheck]:
    checks = [
        python_check(),
        environment_check(),
        core_check(),
        package_check(
            "numpy",
            "NumPy",
            required=True,
            install="pip install -r desktop/requirements.txt",
        ),
        package_check(
            "pandas",
            "pandas",
            required=True,
            install="pip install -r desktop/requirements.txt",
        ),
        package_check(
            "sklearn",
            "scikit-learn",
            required=True,
            install="pip install -r desktop/requirements.txt",
        ),
        package_check(
            "joblib", "joblib", required=True, install="pip install joblib"
        ),
        package_check(
            "xgboost", "XGBoost (optional)", required=False, install="pip install xgboost"
        ),
        package_check(
            "lightgbm", "LightGBM (optional)", required=False, install="pip install lightgbm"
        ),
        package_check(
            "keyring",
            "Credential store",
            required=False,
            install="pip install keyring — otherwise credentials use a 0600 local file.",
        ),
        package_check(
            "notebook",
            "Local Jupyter server (Academy)",
            required=False,
            install="pip install -r desktop/requirements.txt",
        ),
        package_check(
            "ipykernel",
            "IPython kernel (Academy)",
            required=False,
            install="pip install -r desktop/requirements.txt",
        ),
        package_check(
            "matplotlib",
            "Matplotlib (course notebooks)",
            required=False,
            install="pip install -r desktop/requirements.txt",
        ),
        webengine_check(),
    ]
    checks.extend(gpu_checks(full=full))
    checks.append(storage_check([workspace, workspace / "projects"]))
    if extra is not None:
        checks.extend(extra())
    return checks


def cuda_diagnostics() -> str:
    """A plain-text report a user can attach to a bug report (no secrets)."""
    lines = [
        "Furina-ML Desktop GPU diagnostics",
        f"Platform: {platform.platform()}",
        f"Python: {sys.version.split()[0]}",
        f"Executable: {sys.executable}",
        "",
    ]
    for gpu in detect_gpus():
        lines.extend(
            [
                f"GPU {gpu.index}: {gpu.name}",
                f"  VRAM: {gpu.memory_used_mb} / {gpu.memory_total_mb} MB",
                f"  Driver: {gpu.driver_version}",
                f"  Utilization: {gpu.utilization_percent}",
                "",
            ]
        )
    torch_version = package_version("torch")
    lines.append(f"PyTorch: {torch_version or 'not installed'}")
    if torch_version:
        try:
            import torch  # type: ignore

            lines.append(f"Torch CUDA build: {torch.version.cuda or 'CPU-only'}")
            lines.append(f"CUDA available: {torch.cuda.is_available()}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Torch import failed: {type(exc).__name__}: {exc}")
    lines.append(f"nvidia-smi: {shutil.which('nvidia-smi') or 'not found'}")
    return "\n".join(lines)


def path_is_isolated(path: Path, workspace: Path) -> bool:
    return is_within(path, workspace)


def runtime_summary() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        "frozen": bool(getattr(sys, "frozen", False)),
        "sklearn": package_version("sklearn"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "torch": package_version("torch"),
        "cuda_driver": detect_cuda_driver(),
        "cuda_available": detect_cuda_driver() != "" and bool(detect_gpus()),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
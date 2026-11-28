"""Hardware detection and live resource sampling.

No shell is ever involved: ``nvidia-smi`` is invoked as an argument list with a
timeout, and every metric is best-effort. A machine without an NVIDIA driver,
``psutil`` or a readable ``/proc`` still gets a usable snapshot with the missing
values marked ``None`` rather than a crash.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from app.core.paths import disk_usage

Runner = Callable[..., Any]

_NVIDIA_QUERY = (
    "index,name,memory.total,memory.used,utilization.gpu,driver_version,"
    "temperature.gpu,power.draw"
)
_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


@dataclass
class GPUInfo:
    index: int
    name: str
    memory_total_mb: int = 0
    memory_used_mb: int = 0
    utilization_percent: int | None = None
    driver_version: str = ""
    temperature_c: int | None = None
    power_watts: float | None = None
    source: str = "nvidia-smi"

    @property
    def memory_free_mb(self) -> int:
        return max(0, self.memory_total_mb - self.memory_used_mb)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "memory_total_mb": self.memory_total_mb,
            "memory_used_mb": self.memory_used_mb,
            "memory_free_mb": self.memory_free_mb,
            "utilization_percent": self.utilization_percent,
            "driver_version": self.driver_version,
            "temperature_c": self.temperature_c,
            "power_watts": self.power_watts,
        }


def _number(text: str) -> float | None:
    cleaned = str(text or "").strip()
    if not cleaned or cleaned.upper() in ("N/A", "[N/A]", "NOT SUPPORTED"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _int(text: str) -> int | None:
    value = _number(text)
    return None if value is None else int(round(value))


def parse_nvidia_smi(output: str) -> list[GPUInfo]:
    """Parse ``--format=csv,noheader,nounits`` output.

    A driver can print an error sentence to stdout on some systems, so a line
    without at least a name and numeric total memory is skipped.
    """
    gpus: list[GPUInfo] = []
    for line in str(output or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 2:
            continue
        index = _int(cells[0])
        total = _int(cells[2]) if len(cells) > 2 else None
        if index is None or not cells[1] or total is None:
            continue
        gpus.append(
            GPUInfo(
                index=index,
                name=cells[1],
                memory_total_mb=total,
                memory_used_mb=_int(cells[3]) or 0 if len(cells) > 3 else 0,
                utilization_percent=_int(cells[4]) if len(cells) > 4 else None,
                driver_version=cells[5] if len(cells) > 5 else "",
                temperature_c=_int(cells[6]) if len(cells) > 6 else None,
                power_watts=_number(cells[7]) if len(cells) > 7 else None,
            )
        )
    return gpus


def _default_runner(command: Sequence[str]) -> Any:
    return subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        timeout=6,
        check=False,
        creationflags=_NO_WINDOW,
    )


def detect_gpus(runner: Runner | None = None) -> list[GPUInfo]:
    """Query NVIDIA hardware. Returns an empty list when none is present."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    command = [
        executable,
        f"--query-gpu={_NVIDIA_QUERY}",
        "--format=csv,noheader,nounits",
    ]
    call = runner or _default_runner
    try:
        completed = call(command)
    except (OSError, subprocess.SubprocessError, TypeError):
        return []
    output = getattr(completed, "stdout", "") or ""
    if getattr(completed, "returncode", 0) not in (0, None):
        return []
    return parse_nvidia_smi(output)


def cuda_driver_version(runner: Runner | None = None) -> str:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return ""
    call = runner or _default_runner
    try:
        completed = call([executable])
    except (OSError, subprocess.SubprocessError, TypeError):
        return ""
    text = getattr(completed, "stdout", "") or ""
    for token in ("CUDA Version:",):
        if token in text:
            remainder = text.split(token, 1)[1].strip().split()
            return remainder[0] if remainder else ""
    return ""


@dataclass
class MemoryInfo:
    total_mb: int = 0
    available_mb: int = 0
    used_mb: int = 0
    percent: float | None = None


@dataclass
class HWSnapshot:
    timestamp: float
    cpu_percent: float | None = None
    cpu_cores: int = 0
    cpu_name: str = ""
    memory: MemoryInfo = field(default_factory=MemoryInfo)
    gpus: list[GPUInfo] = field(default_factory=list)
    disk_total: int = 0
    disk_used: int = 0
    disk_free: int = 0
    process_count: int | None = None
    top_processes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def disk_percent(self) -> float:
        if not self.disk_total:
            return 0.0
        return 100.0 * self.disk_used / self.disk_total

    @property
    def memory_percent(self) -> float:
        if self.memory.percent is not None:
            return self.memory.percent
        if not self.memory.total_mb:
            return 0.0
        return 100.0 * self.memory.used_mb / self.memory.total_mb

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "cpu_percent": self.cpu_percent,
            "cpu_cores": self.cpu_cores,
            "cpu_name": self.cpu_name,
            "memory": {
                "total_mb": self.memory.total_mb,
                "available_mb": self.memory.available_mb,
                "used_mb": self.memory.used_mb,
                "percent": self.memory_percent,
            },
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "disk": {
                "total": self.disk_total,
                "used": self.disk_used,
                "free": self.disk_free,
                "percent": self.disk_percent,
            },
            "process_count": self.process_count,
            "top_processes": list(self.top_processes),
        }


class _ProcCpu:
    """Fallback CPU sampler using /proc/stat when psutil is absent."""

    def __init__(self) -> None:
        self._last: tuple[int, int] | None = None

    def percent(self) -> float | None:
        try:
            with open("/proc/stat", "r", encoding="ascii") as handle:
                parts = [int(part) for part in handle.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        if self._last is None:
            self._last = (idle, total)
            return None
        idle_delta = idle - self._last[0]
        total_delta = total - self._last[1]
        self._last = (idle, total)
        if total_delta <= 0:
            return None
        return max(0.0, min(100.0, 100.0 * (1.0 - idle_delta / total_delta)))


_PROC_CPU = _ProcCpu()


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            name = completed.stdout.strip()
            if name:
                return name
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _memory_fallback() -> MemoryInfo:
    if sys.platform.startswith("linux"):
        values: dict[str, int] = {}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    key, _, value = line.partition(":")
                    if value.strip().endswith("kB"):
                        values[key] = int(value.split()[0]) // 1024
        except (OSError, ValueError):
            return MemoryInfo()
        total = values.get("MemTotal", 0)
        available = values.get("MemAvailable", values.get("MemFree", 0))
        used = max(0, total - available)
        return MemoryInfo(
            total_mb=total,
            available_mb=available,
            used_mb=used,
            percent=(100.0 * used / total) if total else None,
        )
    return MemoryInfo()


def _top_processes(psutil_module: Any) -> tuple[int | None, list[dict[str, Any]]]:
    try:
        processes = list(psutil_module.process_iter(["pid", "name", "memory_info"]))
    except Exception:  # noqa: BLE001
        return None, []
    rows: list[dict[str, Any]] = []
    for process in processes:
        try:
            info = process.info
            memory = info.get("memory_info")
            rss = int(getattr(memory, "rss", 0) or 0)
            if rss <= 0:
                continue
            rows.append(
                {
                    "pid": info.get("pid"),
                    "name": str(info.get("name") or "?")[:80],
                    "rss_mb": round(rss / (1024 * 1024), 1),
                }
            )
        except Exception:  # noqa: BLE001
            continue
    rows.sort(key=lambda item: item["rss_mb"], reverse=True)
    return len(processes), rows[:5]


def snapshot(workspace: Path | str, *, include_processes: bool = False) -> HWSnapshot:
    """Take one resource sample. Polling is the caller's responsibility."""
    result = HWSnapshot(timestamp=time.time())
    result.cpu_cores = os.cpu_count() or 1
    result.cpu_name = _cpu_name()
    psutil_module = None
    try:
        import psutil  # type: ignore

        psutil_module = psutil
        result.cpu_percent = float(psutil.cpu_percent(interval=None))
        memory = psutil.virtual_memory()
        result.memory = MemoryInfo(
            total_mb=int(memory.total // (1024 * 1024)),
            available_mb=int(memory.available // (1024 * 1024)),
            used_mb=int((memory.total - memory.available) // (1024 * 1024)),
            percent=float(memory.percent),
        )
        if include_processes:
            result.process_count, result.top_processes = _top_processes(psutil_module)
    except Exception:  # noqa: BLE001 - psutil is optional for sampling
        result.cpu_percent = _PROC_CPU.percent()
        result.memory = _memory_fallback()
    total, used, free = disk_usage(workspace)
    result.disk_total, result.disk_used, result.disk_free = total, used, free
    result.gpus = detect_gpus()
    return result


def summarize_gpu(gpus: Sequence[GPUInfo]) -> str:
    if not gpus:
        return "No NVIDIA GPU detected"
    gpu = gpus[0]
    used = gpu.memory_used_mb / 1024 if gpu.memory_used_mb else 0
    total = gpu.memory_total_mb / 1024 if gpu.memory_total_mb else 0
    utilization = f" · {gpu.utilization_percent}%" if gpu.utilization_percent is not None else ""
    return f"{gpu.name} · {used:.1f}/{total:.1f} GB{utilization}"
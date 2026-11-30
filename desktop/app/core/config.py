"""Application configuration.

Stored as JSON next to the logs, never inside a project. Server passwords and
tokens live in :mod:`app.core.secrets` instead, so this file is safe to inspect
and back up.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.jsonutil import utc_now
from app.core.paths import (
    app_data_dir,
    config_path,
    default_workspace,
    ensure_dir,
)

PLATFORM_MODES = ("local", "remote", "hybrid")
THEMES = ("system", "dark", "light")
AUTH_MODES = ("none", "token", "password")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _string(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return default


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _integer(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass
class ServerConfig:
    """One remote Furina-ML deployment. Credentials are referenced, not stored."""

    id: str
    name: str
    base_url: str
    auth_mode: str = "none"
    username: str = ""
    verify_tls: bool = True
    saved_secret: bool = False
    allow_insecure_http: bool = False
    last_connected_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        if data["auth_mode"] not in AUTH_MODES:
            data["auth_mode"] = "none"
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "ServerConfig | None":
        if not isinstance(data, dict):
            return None
        base_url = _string(data.get("base_url")).strip().rstrip("/")
        name = _string(data.get("name")).strip()
        if not base_url:
            return None
        auth_mode = _string(data.get("auth_mode"), "none").lower()
        if auth_mode not in AUTH_MODES:
            auth_mode = "none"
        return cls(
            id=_string(data.get("id")).strip()
            or "srv-" + hashlib.sha1(base_url.encode("utf-8")).hexdigest()[:8],
            name=name or base_url,
            base_url=base_url,
            auth_mode=auth_mode,
            username=_string(data.get("username")),
            verify_tls=_bool(data.get("verify_tls"), True),
            saved_secret=_bool(data.get("saved_secret"), False),
            allow_insecure_http=_bool(data.get("allow_insecure_http"), False),
            last_connected_at=_string(data.get("last_connected_at")),
        )

    def token_key(self) -> str:
        return f"server:{self.id}:token"

    def password_key(self) -> str:
        return f"server:{self.id}:password"


@dataclass
class TrainingDefaults:
    test_size: float = 0.2
    cv_folds: int = 0
    scale_features: bool = True
    random_state: int = 42
    task_type: str = "auto"
    algorithm: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "TrainingDefaults":
        if not isinstance(data, dict):
            return cls()
        return cls(
            test_size=min(0.95, max(0.05, _number(data.get("test_size"), 0.2))),
            cv_folds=max(0, min(10, _integer(data.get("cv_folds"), 0))),
            scale_features=_bool(data.get("scale_features"), True),
            random_state=_integer(data.get("random_state"), 42),
            task_type=_string(data.get("task_type"), "auto"),
            algorithm=_string(data.get("algorithm")),
        )


@dataclass
class AppConfig:
    schema_version: int = 1
    onboarding_complete: bool = False
    platform_mode: str = "local"
    theme: str = "system"
    language: str = "en"
    workspace: str = field(default_factory=lambda: str(default_workspace()))
    model_cache: str = ""
    artifact_root: str = ""
    dataset_root: str = ""
    notify_training_started: bool = True
    notify_training_finished: bool = True
    notify_training_failed: bool = True
    notify_downloads: bool = True
    notify_low_disk: bool = True
    notification_sound: bool = False
    start_minimized: bool = False
    restore_last_project: bool = True
    last_project_id: str = ""
    default_provider: str = "local"
    training: TrainingDefaults = field(default_factory=TrainingDefaults)
    servers: list[ServerConfig] = field(default_factory=list)
    active_server_id: str = ""
    log_level: str = "INFO"
    poll_interval_ms: int = 1500
    monitor_interval_ms: int = 2000
    max_log_lines: int = 5000
    check_updates: bool = True
    update_feed_url: str = ""
    skipped_update_version: str = ""
    telemetry: bool = False
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    # -- derived paths -------------------------------------------------------
    @property
    def workspace_path(self) -> Path:
        return Path(self.workspace).expanduser()

    def model_cache_path(self) -> Path:
        return Path(self.model_cache).expanduser() if self.model_cache else self.workspace_path / "models"

    def artifact_root_path(self) -> Path:
        return Path(self.artifact_root).expanduser() if self.artifact_root else self.workspace_path / "artifacts"

    def dataset_root_path(self) -> Path:
        return Path(self.dataset_root).expanduser() if self.dataset_root else self.workspace_path / "datasets"

    def ensure_directories(self) -> None:
        for path in (
            self.workspace_path,
            self.workspace_path / "projects",
            self.model_cache_path(),
            self.artifact_root_path(),
            self.dataset_root_path(),
        ):
            ensure_dir(path)

    def active_server(self) -> ServerConfig | None:
        return next(
            (server for server in self.servers if server.id == self.active_server_id),
            self.servers[0] if self.servers else None,
        )

    def platform(self) -> str:
        """``local`` (no servers offered) or ``hybrid`` (remote servers offered too).

        Training always defaults to this computer. The legacy ``remote`` mode
        reads as ``hybrid``: remote servers stay available as an explicit choice,
        but they no longer replace local training.
        """
        if self.platform_mode == "remote":
            return "hybrid"
        return self.platform_mode if self.platform_mode in PLATFORM_MODES else "local"

    def providers_allowed(self) -> tuple[bool, bool]:
        return True, self.platform() == "hybrid"

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["servers"] = [server.to_dict() for server in self.servers]
        data["training"] = self.training.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "AppConfig":
        if not isinstance(data, dict):
            return cls()
        config = cls()
        for field_info in dataclasses.fields(cls):
            if field_info.name in ("training", "servers"):
                continue
            if field_info.name not in data:
                continue
            default = getattr(config, field_info.name)
            value = data[field_info.name]
            if isinstance(default, bool):
                setattr(config, field_info.name, _bool(value, default))
            elif isinstance(default, int):
                setattr(config, field_info.name, _integer(value, default))
            elif isinstance(default, float):
                setattr(config, field_info.name, _number(value, default))
            elif isinstance(default, str) and value is not None:
                setattr(config, field_info.name, str(value))
        config.training = TrainingDefaults.from_dict(data.get("training"))
        servers = data.get("servers")
        if isinstance(servers, list):
            config.servers = [
                server
                for server in (ServerConfig.from_dict(item) for item in servers)
                if server is not None
            ]
        if config.theme not in THEMES:
            config.theme = "system"
        if config.platform_mode not in PLATFORM_MODES:
            config.platform_mode = "local"
        if config.log_level not in LOG_LEVELS:
            config.log_level = "INFO"
        config.poll_interval_ms = max(250, min(10000, config.poll_interval_ms))
        config.monitor_interval_ms = max(1000, min(30000, config.monitor_interval_ms))
        config.max_log_lines = max(500, min(50000, config.max_log_lines))
        return config

    def save(self, path: Path | None = None) -> Path:
        target = Path(path) if path else config_path()
        ensure_dir(target.parent)
        self.updated_at = utc_now()
        temp = target.with_name(f".{target.name}.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
            handle.flush()
        try:
            os.chmod(temp, 0o600)
        except OSError:
            pass
        temp.replace(target)
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        """Load the config, never raising on corrupt or missing files."""
        target = Path(path) if path else config_path()
        logger = logging.getLogger("furina.config")
        if not target.exists():
            config = cls()
            config.ensure_directories()
            return config
        try:
            with target.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            return cls.from_dict(raw)
        except (OSError, ValueError) as exc:
            logger.warning("The configuration could not be read: %s", exc)
            backup = target.with_name(f"{target.name}.broken-{utc_now().replace(':', '')}")
            try:
                target.replace(backup)
                logger.warning("Kept the unreadable configuration at %s", backup)
            except OSError:
                pass
            config = cls()
            config.ensure_directories()
            return config


def default_config_path() -> Path:
    return config_path()


def app_data() -> Path:
    return app_data_dir()
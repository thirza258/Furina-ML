"""Credential storage.

The OS keychain is used when ``keyring`` is installed and has a usable backend
(Windows Credential Manager, macOS Keychain, Secret Service on Linux). If it is
not, credentials fall back to a 0600 JSON file in the app data directory and
the UI is told that the fallback is in use. Values are never logged or written
to the application config.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from app.core.paths import ensure_dir

SERVICE_NAME = "Furina-ML Desktop"
_FALLBACK_FILE = "secrets.json"


class SecureStore:
    def __init__(self, directory: Path) -> None:
        self._directory = ensure_dir(directory)
        self._logger = logging.getLogger("furina.secrets")
        self._keyring = None
        try:  # keyring is optional at import time
            import keyring  # type: ignore

            backend = keyring.get_keyring()
            # The fail backend raises on use; treat it as absent.
            name = backend.__class__.__name__.lower()
            if "fail" not in name and "null" not in name:
                self._keyring = keyring
        except Exception:  # noqa: BLE001 - a missing keychain is not fatal
            self._keyring = None

    @property
    def using_keychain(self) -> bool:
        return self._keyring is not None

    @property
    def fallback_path(self) -> Path:
        return self._directory / _FALLBACK_FILE

    def _read_fallback(self) -> dict[str, str]:
        try:
            with self.fallback_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return {str(key): str(value) for key, value in data.items()}
        except (OSError, ValueError, TypeError):
            return {}

    def _write_fallback(self, data: dict[str, str]) -> None:
        temp = self.fallback_path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(temp, 0o600)
        except OSError:
            pass
        temp.replace(self.fallback_path)
        try:
            os.chmod(self.fallback_path, 0o600)
        except OSError:
            pass

    def get(self, key: str) -> str | None:
        if not key:
            return None
        if self._keyring is not None:
            try:
                value = self._keyring.get_password(SERVICE_NAME, key)
                if value is not None:
                    return value
            except Exception:  # noqa: BLE001
                self._logger.warning("Keychain read failed; trying local store.")
        return self._read_fallback().get(key)

    def set(self, key: str, value: str) -> None:
        if not key:
            raise ValueError("A credential key is required.")
        if self._keyring is not None:
            try:
                self._keyring.set_password(SERVICE_NAME, key, value)
                return
            except Exception:  # noqa: BLE001
                self._logger.warning("Keychain write failed; using local store.")
        data = self._read_fallback()
        data[key] = value
        self._write_fallback(data)

    def delete(self, key: str) -> None:
        if self._keyring is not None:
            try:
                self._keyring.delete_password(SERVICE_NAME, key)
            except Exception:  # noqa: BLE001 - absent is fine
                pass
        data = self._read_fallback()
        if key in data:
            data.pop(key, None)
            self._write_fallback(data)

    def has(self, key: str) -> bool:
        return bool(self.get(key))
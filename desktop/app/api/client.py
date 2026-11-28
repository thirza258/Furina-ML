"""HTTP client for a remote Furina-ML deployment.

Only ``requests`` is used. Every call goes through :meth:`_request`, which
maps HTTP failures to an :class:`ApiError` with an explanation and next step.
Tokens are attached as headers and are never included in log records.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from app.core.jsonutil import jsonable

REQUEST_TIMEOUT = 60
TRAIN_TIMEOUT = 60 * 60
DOWNLOAD_TIMEOUT = 60 * 30
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


class ApiError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        suggestion: str = "",
        details: str = "",
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.status = status
        self.suggestion = str(suggestion)
        self.details = str(details)


def normalize_base_url(url: str, *, allow_insecure_http: bool = False) -> str:
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("Enter the Furina-ML server URL.")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("The server URL must start with https:// (or http:// on localhost).")
    if not parsed.hostname:
        raise ValueError("The server URL is missing a host name.")
    if parsed.username or parsed.password:
        raise ValueError(
            "Do not put credentials in the URL. Use the authentication fields instead."
        )
    if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS and not allow_insecure_http:
        raise ValueError(
            "Plain HTTP is only allowed for localhost. Use HTTPS for a remote Furina-ML "
            "server, or explicitly allow insecure HTTP in the server settings."
        )
    cleaned = raw.rstrip("/")
    for suffix in ("/api", "/api/"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
    return cleaned


def _error_message(response: Any) -> tuple[str, str]:
    """Extract a readable message and details from a DRF error response."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip(), str(jsonable(payload))
        if isinstance(payload.get("message"), str):
            return payload["message"], str(jsonable(payload))
        if isinstance(payload.get("error"), str):
            return payload["error"], str(jsonable(payload))
        pieces: list[str] = []
        for key, value in payload.items():
            if isinstance(value, list):
                pieces.append(f"{key}: {', '.join(str(item) for item in value)}")
            elif isinstance(value, str):
                pieces.append(f"{key}: {value}")
        if pieces:
            return "; ".join(pieces), str(jsonable(payload))
    text = getattr(response, "text", "") or ""
    return text.strip()[:500] or "The server returned an error.", text[:4000]


def _suggestion_for(status: int | None) -> str:
    if status == 400:
        return "Check the values in the request. The server rejected them as invalid."
    if status == 401:
        return "Sign in again in Settings → Servers, or check the saved token."
    if status == 403:
        return "This account is not allowed to perform that operation."
    if status == 404:
        return "The server does not expose that endpoint. Check the server version and URL."
    if status == 413:
        return "The dataset is larger than the server's upload limit. Raise MAX_UPLOAD_BYTES on the server or use a smaller file."
    if status == 429:
        return "The server is rate-limiting requests. Wait a moment and retry."
    if status is not None and status >= 500:
        return "The server failed internally. Check its logs and try again."
    return "Check the server URL, network connection and server health."


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        username: str = "",
        password: str = "",
        verify_tls: bool = True,
        allow_insecure_http: bool = False,
        session: Any | None = None,
        timeout: float = REQUEST_TIMEOUT,
        user_agent: str = "Furina-ML-Desktop",
    ) -> None:
        self.base_url = normalize_base_url(
            base_url, allow_insecure_http=allow_insecure_http
        )
        self.verify_tls = bool(verify_tls)
        self.timeout = float(timeout)
        self._token = token or ""
        self._username = username
        self._password = password
        self._csrf = ""
        self._logger = logging.getLogger("furina.api")
        if session is None:
            try:
                import requests  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise ApiError(
                    "The requests package is not installed, so remote servers cannot be used."
                ) from exc
            session = requests.Session()
        self.session = session
        self.session.headers.setdefault("User-Agent", user_agent)
        self.session.headers.setdefault("Accept", "application/json")

    # -- low level -----------------------------------------------------------
    def _url(self, path: str) -> str:
        if not str(path).startswith("/"):
            path = "/" + str(path)
        return f"{self.base_url}{path}"

    def _auth_headers(self, *, unsafe: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        elif self._csrf and unsafe:
            headers["X-CSRFToken"] = self._csrf
        return headers

    def _capture_csrf(self) -> None:
        cookies = getattr(self.session, "cookies", None)
        if cookies is None:
            return
        try:
            value = cookies.get("csrftoken")
        except Exception:  # noqa: BLE001
            value = None
        if value:
            self._csrf = str(value)

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        unsafe: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        unsafe_method = method.upper() not in ("GET", "HEAD", "OPTIONS")
        if unsafe is not None:
            unsafe_method = unsafe
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.update(self._auth_headers(unsafe=unsafe_method))
        url = self._url(path)
        try:
            response = self.session.request(
                method.upper(),
                url,
                timeout=timeout or self.timeout,
                verify=self.verify_tls,
                headers=headers,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - requests exceptions are varied
            name = type(exc).__name__
            self._logger.warning(
                "Remote request failed: %s %s (%s)", method.upper(), path, name
            )
            if "SSL" in name or "certificate" in str(exc).lower():
                raise ApiError(
                    "The server's TLS certificate could not be verified.",
                    suggestion=(
                        "Install a valid certificate on the server. Only disable TLS "
                        "verification for a server you control."
                    ),
                    details=str(exc),
                ) from exc
            raise ApiError(
                "The Furina-ML server could not be reached.",
                suggestion=(
                    "Check the server URL, that the server is running, and your network "
                    "connection. Offline work in local projects is still available."
                ),
                details=f"{name}: {exc}",
            ) from exc
        self._capture_csrf()
        status = int(getattr(response, "status_code", 0) or 0)
        self._logger.info(
            "Remote request",
            extra={
                "channel": "api",
                "method": method.upper(),
                "path": path.split("?")[0],
                "status": status,
            },
        )
        if status >= 400:
            message, details = _error_message(response)
            raise ApiError(
                message,
                status=status,
                suggestion=_suggestion_for(status),
                details=details,
            )
        return response

    def _json(self, response: Any) -> Any:
        try:
            return jsonable(response.json())
        except ValueError as exc:
            raise ApiError(
                "The server returned a response that was not valid JSON.",
                suggestion="Check that the URL points at a Furina-ML API, not a proxy error page.",
                details=str(exc),
            ) from exc

    # -- authentication ------------------------------------------------------
    def login(self) -> dict[str, Any]:
        """Sign in with Django's session endpoint, which is what the API uses."""
        if not self._username or not self._password:
            raise ApiError("Enter a username and password for this server.")
        self._request("GET", "/api/auth/session/", timeout=20)
        response = self._request(
            "POST",
            "/api/auth/login/",
            json={"username": self._username, "password": self._password},
            timeout=30,
        )
        payload = self._json(response)
        if isinstance(payload, dict) and payload.get("authenticated") is False:
            raise ApiError(
                "The server did not accept those credentials.",
                status=401,
                suggestion="Check the username and password, then try again.",
            )
        self._logger.info("Signed in to remote server", extra={"channel": "api"})
        return payload if isinstance(payload, dict) else {}

    def authenticate(self) -> None:
        if self._username and self._password and not self._token:
            self.login()

    # -- endpoints -----------------------------------------------------------
    def health(self) -> dict[str, Any]:
        payload = self._json(self._request("GET", "/api/health/", timeout=15))
        if not isinstance(payload, dict):
            raise ApiError("The server health check returned an unexpected response.")
        return payload

    def test_connection(self) -> dict[str, Any]:
        payload = self.health()
        if self._username and self._password and not self._token:
            try:
                self.login()
                payload["authenticated"] = True
            except ApiError as exc:
                payload["authenticated"] = False
                payload["authentication_error"] = exc.message
        return payload

    def list_datasets(self) -> list[dict[str, Any]]:
        payload = self._json(self._request("GET", "/api/datasets/"))
        return payload if isinstance(payload, list) else []

    def upload_dataset(self, path: Path | str, *, name: str = "") -> dict[str, Any]:
        source = Path(path)
        if not source.is_file():
            raise ApiError("The dataset file could not be found for upload.")
        with source.open("rb") as handle:
            payload = self._json(
                self._request(
                    "POST",
                    "/api/datasets/upload/",
                    files={"file": (source.name, handle, "application/octet-stream")},
                    data={"name": name or source.stem},
                    timeout=DOWNLOAD_TIMEOUT,
                )
            )
        if not isinstance(payload, dict) or not payload.get("id"):
            raise ApiError("The server did not return the uploaded dataset's id.")
        return payload

    def train(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        response = self._json(
            self._request("POST", "/api/train/", json=dict(payload), timeout=TRAIN_TIMEOUT)
        )
        if not isinstance(response, dict):
            raise ApiError("The server returned an unexpected training response.")
        return response

    def get_run(self, run_id: str) -> dict[str, Any]:
        response = self._json(self._request("GET", f"/api/runs/{run_id}/"))
        if not isinstance(response, dict):
            raise ApiError("The server returned an unexpected run response.")
        return response

    def list_runs(self) -> list[dict[str, Any]]:
        payload = self._json(self._request("GET", "/api/runs/"))
        return payload if isinstance(payload, list) else []

    def predict(self, run_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        payload = self._json(
            self._request("POST", f"/api/runs/{run_id}/predict/", json={"rows": rows})
        )
        if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
            return payload["predictions"]
        raise ApiError("The server returned an unexpected prediction response.")

    def download_file(self, path: str, destination: Path | str) -> Path:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.part")
        try:
            response = self._request(
                "GET", path, timeout=DOWNLOAD_TIMEOUT, stream=True
            )
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            temporary.replace(target)
        except ApiError:
            temporary.unlink(missing_ok=True)
            raise
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise ApiError(
                "The downloaded file could not be saved.",
                suggestion="Check free disk space and the destination permissions.",
                details=str(exc),
            ) from exc
        return target

    def download_model(self, run_id: str, destination: Path | str) -> Path:
        return self.download_file(f"/api/runs/{run_id}/download_model/", destination)

    def download_report(self, run_id: str, destination: Path | str) -> Path:
        return self.download_file(f"/api/runs/{run_id}/report/?format=md", destination)

    def cancel_run(self, run_id: str) -> None:
        self._request("DELETE", f"/api/runs/{run_id}/")

    def server_version(self) -> str:
        payload = self.health()
        return str(payload.get("version") or payload.get("app_version") or "")


def token_from_environment() -> str:
    """Convenience for CI and advanced users; never logged."""
    return os.environ.get("FURINA_API_TOKEN", "")
"""An embedded browser for the desktop's private Jupyter server.

Qt WebEngine is optional and imported lazily, the first time a notebook opens,
so the smoke test, offscreen CI and installs without it never start a
Chromium process. Without WebEngine the view says so and the Academy opens
notebooks in the system browser instead.

The view only navigates within the local server's origin. Any other link (a
reference in a lesson, documentation) opens in the system browser. The server
token never appears in a URL: a request interceptor adds it as an
``Authorization`` header to requests for that origin only. The browser profile
is off the record, so the login cookie Jupyter sets never lands on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QLabel, QStackedWidget, QVBoxLayout, QWidget


def webengine_available() -> bool:
    try:
        import PyQt6.QtWebEngineWidgets  # noqa: F401
    except ImportError:
        return False
    return True


def _same_origin(url: QUrl, origin: QUrl) -> bool:
    return (
        url.scheme() in ("http", "ws")
        and url.host() == origin.host()
        and url.port() == origin.port()
    )


class NotebookView(QWidget):
    """Shows one page of the local Jupyter server, or a placeholder."""

    title_changed = pyqtSignal(str)
    loaded = pyqtSignal(bool)

    def __init__(self, downloads: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._downloads = downloads
        self._origin = QUrl()
        self._token = b""
        self._view = None
        self._interceptor = None
        self._page = None
        self._profile = None
        self.last_load_ok: bool | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack)
        self._placeholder = QLabel(
            "Double-click a lesson to open its notebook here.\n\n"
            "Notebooks run in a private Jupyter server on this computer. Your edits are "
            "saved in the workspace's notebooks folder; the bundled originals never change."
        )
        self._placeholder.setObjectName("muted")
        self._placeholder.setWordWrap(True)
        self._placeholder.setMargin(24)
        self._stack.addWidget(self._placeholder)

    @property
    def embedded(self) -> bool:
        return webengine_available()

    def show_message(self, text: str) -> None:
        self._placeholder.setText(text)
        self._stack.setCurrentWidget(self._placeholder)

    def _ensure_view(self) -> bool:
        if self._view is not None:
            return True
        if not webengine_available():
            return False
        from PyQt6.QtWebEngineCore import (
            QWebEnginePage,
            QWebEngineProfile,
            QWebEngineUrlRequestInterceptor,
        )
        from PyQt6.QtWebEngineWidgets import QWebEngineView

        view_owner = self

        class TokenInterceptor(QWebEngineUrlRequestInterceptor):
            """Authenticates requests to the local server, and only those."""

            def interceptRequest(self, info):  # noqa: N802
                if view_owner._token and _same_origin(info.requestUrl(), view_owner._origin):
                    info.setHttpHeader(b"Authorization", b"token " + view_owner._token)

        class LocalOnlyPage(QWebEnginePage):
            def acceptNavigationRequest(self, url, navigation_type, is_main_frame):  # noqa: N802
                if not is_main_frame:
                    return True  # content inside the page, such as a notebook output frame
                if url.scheme() in ("data", "blob", "about") or _same_origin(url, view_owner._origin):
                    return True
                if url.scheme() in ("http", "https", "mailto"):
                    QDesktopServices.openUrl(url)
                return False

            def javaScriptConsoleMessage(self, level, message, line, source):  # noqa: N802
                # JupyterLab is chatty in the console; keep it in the log, not on stdout.
                logging.getLogger("furina.notebook").debug("js %s:%s %s", source, line, message)

            def createWindow(self, _window_type):  # noqa: N802
                # Links that ask for a new tab: local ones replace this view, the rest
                # go to the system browser (handled by acceptNavigationRequest).
                popup = LocalOnlyPage(view_owner._profile, view_owner)
                popup.urlChanged.connect(lambda url, page=popup: view_owner._from_popup(page, url))
                return popup

        self._profile = QWebEngineProfile(self)  # no storage name: off the record
        self._interceptor = TokenInterceptor(self._profile)
        self._profile.setUrlRequestInterceptor(self._interceptor)
        self._profile.downloadRequested.connect(self._download)
        self._view = QWebEngineView(self)
        self._page = LocalOnlyPage(self._profile, self._view)
        self._view.setPage(self._page)
        self._view.titleChanged.connect(self.title_changed.emit)
        self._view.loadFinished.connect(self._load_finished)
        self._stack.addWidget(self._view)
        return True

    def _load_finished(self, ok: bool) -> None:
        self.last_load_ok = bool(ok)
        self.loaded.emit(bool(ok))

    def _from_popup(self, page, url: QUrl) -> None:
        if _same_origin(url, self._origin) and self._view is not None:
            self._view.setUrl(url)
        page.deleteLater()

    def _download(self, request) -> None:
        self._downloads.mkdir(parents=True, exist_ok=True)
        request.setDownloadDirectory(str(self._downloads))
        request.accept()
        window = self.window()
        if hasattr(window, "statusBar"):
            window.statusBar().showMessage(f"Downloading to {self._downloads}", 6000)

    def open(self, url: str, token: str = "") -> bool:
        """Show url in the embedded view; False when WebEngine is unavailable.

        token authenticates requests to url's origin as a header, never in the URL.
        """
        target = QUrl(url)
        self._origin = QUrl(f"{target.scheme()}://{target.host()}:{target.port()}")
        self._token = token.encode("ascii")
        if not self._ensure_view():
            return False
        self.last_load_ok = None
        self._view.setUrl(target)
        self._stack.setCurrentWidget(self._view)
        return True

    def current_url(self) -> str:
        return self._view.url().toString() if self._view is not None else ""

    def clear(self, message: str = "") -> None:
        if self._view is not None:
            self._view.setUrl(QUrl("about:blank"))
        if message:
            self.show_message(message)

    def shutdown(self) -> None:
        """Delete the view (and its page) before the profile, as Qt WebEngine requires."""
        from PyQt6 import sip

        if self._view is not None:
            sip.delete(self._view)
            self._view = None
            self._page = None
        if self._profile is not None:
            self._profile.setUrlRequestInterceptor(None)
            sip.delete(self._profile)
            self._profile = None
            self._interceptor = None
        self._token = b""

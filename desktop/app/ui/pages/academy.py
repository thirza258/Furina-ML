"""F25 — Academy: course notebooks, run locally inside the app.

Lessons open in an embedded view of the desktop's private Jupyter server
(app.local.jupyter): the server, the kernels and the notebooks all live on this
computer, and nothing needs JupyterHub, Docker, a separate Jupyter install or a
network connection. Each lesson is the learner's own copy in the workspace.
"""

from __future__ import annotations

import time
from pathlib import Path

from PyQt6.QtCore import QTimer, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.jsonutil import read_json, write_json
from app.core.paths import ensure_dir
from app.local.jupyter import JupyterError, ServerInfo, jupyter_available, templates_root
from app.ui.pages.base import BasePage, content_layout
from app.ui.widgets.common import InfoBanner, PageHeader
from app.ui.widgets.notebook_view import NotebookView

COURSES = (
    ("math-foundations", "Math Foundations"),
    ("neural-networks", "Neural Networks"),
    ("autograd", "Autograd"),
    ("base-models", "Base Models"),
    ("cuda-base-models", "Base Models in C, C++ and CUDA"),
    ("intermediate-models", "Intermediate Models"),
    ("transformers", "Transformers"),
    ("llms", "LLMs"),
    ("vision-language", "Vision-Language"),
    ("voice", "Voice"),
    ("workbench", "Furina Workbench"),
)
DATA_SCIENCE_COURSES = (
    ("introduction-to-data-science", "DS01 · Introduction to Data Science"),
    ("mathematics-for-data-science", "DS02 · Mathematics for Data Science"),
    ("probability-fundamentals", "DS03 · Probability Fundamentals"),
    ("statistics-fundamentals", "DS04 · Statistics Fundamentals"),
    ("python-for-data-science", "DS05 · Python Programming for Data Science"),
    ("numpy-fundamentals", "DS06 · NumPy Fundamentals"),
    ("pandas-fundamentals", "DS07 · pandas Fundamentals"),
    ("data-collection", "DS08 · Data Collection"),
    ("sql-for-data-science", "DS09 · SQL for Data Science"),
    ("data-cleaning", "DS10 · Data Cleaning"),
    ("data-visualization-fundamentals", "DS11 · Data Visualization Fundamentals"),
    ("introduction-to-eda", "DS12 · Introduction to EDA"),
    ("advanced-python-for-data-analysis", "DS13 · Advanced Python for Data Analysis"),
    ("advanced-pandas", "DS14 · Advanced Pandas"),
    ("advanced-sql", "DS15 · Advanced SQL"),
    ("statistical-inference", "DS16 · Statistical Inference"),
    ("hypothesis-testing", "DS17 · Hypothesis Testing"),
    ("advanced-eda", "DS18 · Advanced EDA"),
    ("data-visualization-storytelling", "DS19 · Visualization & Storytelling"),
    ("feature-engineering", "DS20 · Feature Engineering"),
    ("business-analytics", "DS21 · Business Analytics"),
    ("experimental-design", "DS22 · Experimental Design"),
    ("time-series-analysis", "DS23 · Time-Series Analysis"),
    ("web-scraping", "DS24 · Data Acquisition & Web Scraping"),
    ("advanced-statistical-modeling", "DS25 · Advanced Statistical Modeling"),
    ("bayesian-statistics", "DS26 · Bayesian Statistics"),
    ("multivariate-statistics", "DS27 · Multivariate Statistics"),
    ("causal-inference", "DS28 · Causal Inference"),
    ("advanced-time-series", "DS29 · Advanced Time-Series Analysis"),
    ("survival-analysis", "DS30 · Survival Analysis"),
    ("geospatial-data-science", "DS31 · Geospatial Data Science"),
    ("text-analytics", "DS32 · Text Analytics & NLP"),
    ("network-analytics", "DS33 · Network & Graph Analytics"),
    ("advanced-visualization", "DS34 · Advanced Data Visualization"),
    ("data-mining-patterns", "DS35 · Data Mining & Pattern Discovery"),
    ("advanced-experimental-analysis", "DS36 · Advanced Experimental Analysis"),
    ("statistical-learning-theory", "DS37 · Statistical Learning Theory"),
    ("advanced-bayesian-computation", "DS38 · Advanced Bayesian Computation"),
    ("causal-inference-advanced", "DS39 · Advanced Causal Inference"),
    ("nonparametric-statistics", "DS40 · Nonparametric Statistics"),
    ("high-dimensional-statistics", "DS41 · High-Dimensional Statistics"),
    ("advanced-econometrics", "DS42 · Advanced Econometrics"),
    ("probabilistic-graphical-models", "DS43 · Probabilistic Graphical Models"),
    ("advanced-optimization", "DS44 · Advanced Optimization"),
    ("distributed-data-processing", "DS45 · Distributed Data Processing"),
    ("streaming-data-science", "DS46 · Streaming Data Science"),
    ("data-engineering-for-scientists", "DS47 · Data Engineering for Scientists"),
    ("scientific-computing", "DS48 · Scientific Computing"),
    ("prescriptive-analytics", "DS49 · Predictive & Prescriptive Analytics"),
    ("research-methods", "DS50 · Research Methods & Reproducibility"),
    ("computer-vision", "DS51 · Computer Vision & Deep Visual Learning"),
    ("recommendation-systems", "DS52 · Recommendation Systems"),
    ("reinforcement-learning", "DS53 · Reinforcement Learning & Decision Intelligence"),
    ("graph-machine-learning", "DS54 · Graph Machine Learning & GNNs"),
    ("production-ml-engineering", "DS55 · Production ML Engineering & MLOps"),
    ("vector-search-retrieval", "DS56 · Vector Search & Information Retrieval"),
    ("language-models-from-scratch", "DS57 · Language Models from Scratch"),
    ("diffusion-generative-models", "DS58 · Diffusion & Generative Models"),
)

START_TIMEOUT_SECONDS = 180


def notebooks_root() -> Path | None:
    """The bundled course notebooks (templates)."""
    return templates_root()


class AcademyPage(BasePage):
    def _build(self) -> None:
        layout = content_layout(self)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.page_header = PageHeader(
            "Academy",
            "Machine learning and data science notebooks that run on this computer. Progress is tracked locally.",
        )
        header_layout.addWidget(self.page_header, 1)
        self.home_button = QPushButton("Jupyter home")
        self.home_button.setToolTip("Browse your notebooks folder in the local Jupyter server.")
        self.home_button.clicked.connect(lambda: self._request(None))
        header_layout.addWidget(self.home_button)
        self.browser_button = QPushButton("Open in browser")
        self.browser_button.setToolTip("Open the current notebook in your web browser instead.")
        self.browser_button.clicked.connect(self._open_in_browser)
        header_layout.addWidget(self.browser_button)
        self.stop_button = QPushButton("Stop Jupyter")
        self.stop_button.setToolTip("Stop the local Jupyter server and its kernels. Notebooks are saved.")
        self.stop_button.clicked.connect(self._stop)
        header_layout.addWidget(self.stop_button)
        self.folder_button = QPushButton("Notebooks folder")
        self.folder_button.setToolTip("Show your notebook copies in the file manager.")
        self.folder_button.clicked.connect(self._open_folder)
        header_layout.addWidget(self.folder_button)
        layout.addWidget(header)

        self.banner = InfoBanner(
            "Notebooks run locally",
            "Double-click a lesson to open it. A private Jupyter server and its Python kernel "
            "run on this computer; your copy of each notebook is saved in the workspace and "
            "the bundled originals never change.",
            severity="info",
        )
        layout.addWidget(self.banner)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Course / lesson", "Notebook"])
        self.tree.setAlternatingRowColors(True)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemDoubleClicked.connect(self._open_item)
        left_layout.addWidget(self.tree, 1)
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("muted")
        left_layout.addWidget(self.progress_label)
        self.server_label = QLabel("")
        self.server_label.setObjectName("faint")
        self.server_label.setWordWrap(True)
        left_layout.addWidget(self.server_label)
        splitter.addWidget(left)
        self.view = NotebookView(self.context.config.workspace_path / "downloads")
        self.view.title_changed.connect(lambda title: self.status(f"Notebook · {title}", 4000))
        splitter.addWidget(self.view)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([320, 960])
        layout.addWidget(splitter, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._poll)
        self._pending: Path | None = None
        self._pending_home = False
        self._started_at = 0.0
        self._last_target: Path | None = None
        self._root = notebooks_root()
        self._progress_path = ensure_dir(self.context.config.workspace_path / "academy") / "progress.json"
        self._progress: dict[str, bool] = {
            str(key): bool(value)
            for key, value in (read_json(self._progress_path, {}) or {}).items()
        }
        self._loading = False
        if not jupyter_available():
            self.banner.message.setText(
                "The bundled Jupyter server is missing from this installation, so lessons "
                "open in your default notebook editor instead. Reinstall Furina-ML Desktop, or "
                "install desktop/requirements.txt in a source checkout."
            )
        self._populate()
        self._update_server_label()

    def refresh(self) -> None:
        self._progress = {
            str(key): bool(value)
            for key, value in (read_json(self._progress_path, {}) or {}).items()
        }
        self._populate()
        self._update_server_label()

    def _populate(self) -> None:
        self._loading = True
        self.tree.clear()
        if self._root is None:
            self.banner.message.setText(
                "The bundled notebooks folder was not found in this installation. "
                "Reinstall Furina-ML Desktop or use a source checkout."
            )
            for button in (self.home_button, self.browser_button, self.folder_button):
                button.setEnabled(False)
            self._loading = False
            return
        total = 0
        done = 0
        for folder, title in COURSES + DATA_SCIENCE_COURSES:
            directory = self._root / folder
            notebooks = sorted(directory.glob("*.ipynb")) if directory.is_dir() else []
            if not notebooks:
                continue
            course_item = QTreeWidgetItem([title, f"{len(notebooks)} notebooks"])
            course_item.setFlags(course_item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            self.tree.addTopLevelItem(course_item)
            course_item.setExpanded(True)
            for notebook in notebooks:
                key = f"{folder}/{notebook.name}"
                item = QTreeWidgetItem([notebook.stem.replace("_", " ").title(), notebook.name])
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked if self._progress.get(key) else Qt.CheckState.Unchecked,
                )
                item.setData(0, Qt.ItemDataRole.UserRole, str(notebook))
                course_item.addChild(item)
                total += 1
                done += 1 if self._progress.get(key) else 0
        for index in range(self.tree.columnCount()):
            self.tree.resizeColumnToContents(index)
        self.progress_label.setText(
            f"{done} of {total} notebook(s) marked complete"
            if total
            else "No notebooks were found in the bundled folders."
        )
        self._loading = False

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._loading or column != 0:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if not path:
            return
        relative = Path(str(path)).relative_to(self._root).as_posix() if self._root else str(path)
        self._progress[relative] = item.checkState(0) == Qt.CheckState.Checked
        try:
            write_json(self._progress_path, self._progress)
        except OSError as exc:
            self.status(f"Could not save progress: {exc}")
            return
        done = sum(1 for value in self._progress.values() if value)
        self.progress_label.setText(f"{done} notebook(s) marked complete")

    # -- opening notebooks ---------------------------------------------------
    def _open_item(self, item: QTreeWidgetItem, _column: int) -> None:
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if path:
            self._request(Path(str(path)))

    def _request(self, template: Path | None) -> None:
        """Open a lesson (or the Jupyter home page when template is None)."""
        jupyter = self.context.jupyter()
        target = jupyter.workspace_copy(template) if template is not None else None
        if not jupyter_available():
            if target is not None:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
            return
        info = jupyter.info
        if info is not None:
            self._show(info, target)
            return
        try:
            jupyter.start()
        except JupyterError as exc:
            QMessageBox.warning(self, "Jupyter could not start", str(exc))
            return
        self._pending, self._pending_home = target, target is None
        self._started_at = time.monotonic()
        self.view.show_message("Starting the local Jupyter server…\n\nThe first start can take a few seconds.")
        self._update_server_label("Starting the local Jupyter server…")
        self._timer.start()

    def _poll(self) -> None:
        jupyter = self.context.jupyter()
        try:
            info = jupyter.poll_ready()
        except JupyterError as exc:
            self._timer.stop()
            self.view.show_message(str(exc))
            self._update_server_label()
            return
        if info is None:
            if time.monotonic() - self._started_at > START_TIMEOUT_SECONDS:
                self._timer.stop()
                jupyter.stop()
                self.view.show_message(
                    f"The local Jupyter server did not start within {START_TIMEOUT_SECONDS} "
                    f"seconds. Details are in {jupyter.log_path}."
                )
                self._update_server_label()
            return
        self._timer.stop()
        self._update_server_label()
        if self._pending is not None or self._pending_home:
            self._show(info, self._pending)
        self._pending, self._pending_home = None, False

    def _url(self, info: ServerInfo, target: Path | None) -> str:
        jupyter = self.context.jupyter()
        return jupyter.notebook_url(info, target) if target is not None else jupyter.tree_url(info)

    def _show(self, info: ServerInfo, target: Path | None) -> None:
        self._last_target = target
        url = self._url(info, target)
        if self.view.open(url, info.token):
            self.status(f"Opened {target.name if target else 'Jupyter home'} on this computer")
            return
        self._open_system_browser(info, url)
        self.view.show_message(
            "Opened in your web browser: the embedded notebook view needs Qt WebEngine, "
            "which is not installed. The notebook still runs on this computer."
        )

    def _open_in_browser(self) -> None:
        info = self.context.jupyter().info
        if info is None:
            self._request(self._last_target)
            return
        self._open_system_browser(info, self._url(info, self._last_target))

    def _open_system_browser(self, info: ServerInfo, url: str) -> None:
        # The browser gets a private redirect file, not a tokenized URL, so the
        # token never appears in its command line or a link the user copies.
        try:
            launcher = self.context.jupyter().browser_launcher(info, url)
        except (JupyterError, OSError) as exc:
            QMessageBox.warning(self, "Could not open the browser", str(exc))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(launcher)))

    def _stop(self) -> None:
        self._timer.stop()
        self.context.jupyter().stop()
        self.view.clear("The local Jupyter server is stopped. Double-click a lesson to start it again.")
        self._update_server_label()
        self.status("Jupyter stopped; notebooks are saved in your workspace")

    def _open_folder(self) -> None:
        jupyter = self.context.jupyter()
        try:
            jupyter.prepare()
        except OSError as exc:
            QMessageBox.warning(self, "Could not prepare the notebooks folder", str(exc))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(jupyter.root_dir)))

    def _update_server_label(self, text: str = "") -> None:
        jupyter = self.context.jupyter()
        info = jupyter.info
        if not text:
            text = (
                f"Jupyter is running on this computer (127.0.0.1:{info.port}) · "
                f"notebooks in {jupyter.root_dir}"
                if info is not None
                else f"Jupyter starts when you open a lesson · notebooks in {jupyter.root_dir}"
            )
        self.server_label.setText(text)
        self.stop_button.setEnabled(jupyter.is_running())

    def shutdown(self) -> None:
        self._timer.stop()
        self.view.shutdown()

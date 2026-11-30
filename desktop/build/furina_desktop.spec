# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for Furina-ML Desktop.

Run from ``desktop/build``:
    pyinstaller --clean --noconfirm furina_desktop.spec

The shared Django-free engine is collected from ``backend/core/ml``; nothing
from Django is imported by the desktop entry point, so PyInstaller's analysis
only pulls in the ML modules the desktop actually uses.

The Academy's local Jupyter server and kernels run from this same executable
(see ``app/jupyter_entry.py``). Their packages are collected by
``jupyter_bundle.py`` from the dependency closure of notebook, jupyterlab,
ipykernel and matplotlib, together with Jupyter's share/ and etc/ trees.
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

SPEC_DIR = Path(SPECPATH)
if str(SPEC_DIR) not in sys.path:
    sys.path.insert(0, str(SPEC_DIR))
import jupyter_bundle  # noqa: E402
DESKTOP = SPEC_DIR.parent
REPO = DESKTOP.parent
BACKEND = REPO / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
RESOURCES = DESKTOP / "resources"
NOTEBOOKS = REPO / "notebooks"
VERSION = os.environ.get("FURINA_DESKTOP_VERSION", "1.0.0")

if sys.platform.startswith("win"):
    ICON = RESOURCES / "icons" / "app.ico"
elif sys.platform == "darwin":
    ICON = RESOURCES / "icons" / "app.icns"
else:
    ICON = None

datas = []
if RESOURCES.is_dir():
    datas.append((str(RESOURCES), "resources"))
if NOTEBOOKS.is_dir():
    datas.append((str(NOTEBOOKS), "notebooks"))

# PyInstaller has no reliable hook for these two wheels' native libraries;
# collect the package lib/ directories and VERSION files explicitly.
native_binaries = collect_dynamic_libs("xgboost") + collect_dynamic_libs("lightgbm")
datas += collect_data_files("xgboost") + collect_data_files("lightgbm")

# The local Jupyter server, its kernels and the course notebooks' libraries.
jupyter_datas, jupyter_binaries, jupyter_hiddenimports = jupyter_bundle.collect()
datas += jupyter_datas
native_binaries += jupyter_binaries

hiddenimports = collect_submodules("core.ml") + jupyter_hiddenimports
# The embedded notebook view (Qt WebEngine) is imported lazily by the Academy.
hiddenimports += ["PyQt6.QtWebEngineWidgets", "PyQt6.QtWebEngineCore"]
# scipy's vendored array_api_compat loads these modules dynamically; without
# them a frozen sklearn import fails with ModuleNotFoundError.
hiddenimports += collect_submodules("scipy._external.array_api_compat")
# The desktop imports these lazily inside workers; make the dependency explicit.
hiddenimports += [
    "sklearn",
    "sklearn.pipeline",
    "sklearn.compose",
    "sklearn.impute",
    "sklearn.preprocessing",
    "sklearn.model_selection",
    "sklearn.metrics",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.neural_network",
    "sklearn.svm",
    "sklearn.tree",
    "sklearn.naive_bayes",
    "sklearn.neighbors",
    "sklearn.discriminant_analysis",
    "xgboost",
    "lightgbm",
    "pandas",
    "pyarrow",
    "numpy",
    "scipy",
    "joblib",
]

a = Analysis(
    [str(DESKTOP / "run.py")],
    pathex=[str(DESKTOP), str(BACKEND)],
    binaries=native_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "pytest",
        "PyQt5",
        "PySide6",
        "django",
        "rest_framework",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Furina-ML",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON) if ICON and ICON.exists() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Furina-ML",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Furina-ML.app",
        icon=str(ICON) if ICON and ICON.exists() else None,
        bundle_identifier="ml.furina.desktop",
        info_plist={
            "CFBundleDisplayName": "Furina-ML",
            "CFBundleName": "Furina-ML",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSRequiresAquaSystemAppearance": False,
        },
    )
"""What PyInstaller must collect for the desktop's local Jupyter server.

The notebook server and its kernels are not reachable from the desktop's own
imports, and many of their dependencies load modules or data files dynamically
(jsonschema format checkers, Jupyter extension configs, JupyterLab assets).
Instead of a hand-written list that silently misses one, the spec collects every
package in the runtime dependency closure of the Jupyter distributions below,
following the extras that dependents request (``jsonschema[format-nongpl]``,
for example), plus Jupyter's data and config directories from the build
environment.
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, distribution, packages_distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# The server, the kernel and the libraries course notebooks import.
JUPYTER_ROOTS = ("notebook", "jupyterlab", "ipykernel", "matplotlib")
# Never collected: build tools and test-only packages pulled in by markers we
# cannot evaluate at build time.
EXCLUDED_IMPORTS = {"setuptools", "pip", "wheel", "pytest", "_pytest", "PyInstaller"}
# Standard-library modules notebooks import at run time that the desktop never
# does; GUI toolkits and the test suite stay out.
EXCLUDED_STDLIB = {"tkinter", "turtle", "turtledemo", "idlelib", "test", "lib2to3", "ensurepip", "venv"}


def _installed(name: str) -> bool:
    try:
        distribution(name)
    except PackageNotFoundError:
        return False
    return True


def dependency_closure(roots=JUPYTER_ROOTS) -> set[str]:
    """Canonical names of the distributions the roots need at run time."""
    seen: set[tuple[str, frozenset[str]]] = set()
    stack = [(canonicalize_name(root), frozenset()) for root in roots]
    while stack:
        name, extras = stack.pop()
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        for raw in dist.requires or []:
            requirement = Requirement(raw)
            marker = requirement.marker
            if marker is not None and not any(marker.evaluate({"extra": extra}) for extra in ("", *extras)):
                continue
            stack.append((canonicalize_name(requirement.name), frozenset(requirement.extras)))
    return {name for name, _extras in seen if _installed(name)}


def import_names(distributions: set[str]) -> list[str]:
    """Top-level import packages provided by the given distributions."""
    owners: dict[str, set[str]] = {}
    for module, dists in packages_distributions().items():
        for dist in dists:
            owners.setdefault(canonicalize_name(dist), set()).add(module)
    names: set[str] = set()
    for dist in distributions:
        names |= {
            module
            for module in owners.get(dist, ())
            if module.isidentifier() and not module.startswith("_") and module not in EXCLUDED_IMPORTS
        }
    return sorted(names)


def stdlib_imports() -> list[str]:
    return sorted(
        name
        for name in sys.stdlib_module_names
        if not name.startswith("_") and name not in EXCLUDED_STDLIB
    )


def jupyter_data() -> list[tuple[str, str]]:
    """Jupyter's share/ and etc/ trees (JupyterLab assets, extension configs)."""
    prefix = Path(sys.prefix)
    pairs = []
    for relative in ("share/jupyter", "etc/jupyter"):
        source = prefix / relative
        if source.is_dir():
            pairs.append((str(source), relative))
    return pairs


def collect():
    """(datas, binaries, hiddenimports) for the spec."""
    from PyInstaller.utils.hooks import collect_all

    datas, binaries, hiddenimports = [], [], []
    for package in import_names(dependency_closure()):
        try:
            package_datas, package_binaries, package_imports = collect_all(package)
        except Exception as exc:  # noqa: BLE001 - one odd package must not stop the build
            print(f"furina: not collecting {package}: {exc}")
            continue
        datas += package_datas
        binaries += package_binaries
        hiddenimports += package_imports
    datas += jupyter_data()
    hiddenimports += stdlib_imports()
    return datas, binaries, hiddenimports

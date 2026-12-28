"""Helpers to write Academy notebooks as clean nbformat-4 JSON.

A notebook generator script imports these, builds a list of cells and calls
``write``. The conventions match the ML Course Library notebooks:

- ``your_turn(...)`` introduces a ✍️ exercise;
- ``reference(...)`` is a collapsed cell, tagged ``reference``, defining
  ``<name>_reference``;
- the stub cell defines ``<name>`` with ``# ✍️ Your code here`` and
  ``raise NotImplementedError``;
- the check cell is ``<name> = practice("<name>", <name>, <name>_reference, cases=[...])``.

Put ``"..." + PRACTICE`` at the end of the setup cell so ``practice`` exists.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str, *, tags: list[str] | None = None, hidden: bool = False) -> dict:
    metadata: dict = {}
    if hidden:
        metadata["jupyter"] = {"source_hidden": True}
    if tags:
        metadata["tags"] = tags
    return {"cell_type": "code", "execution_count": None, "metadata": metadata, "outputs": [], "source": text.strip("\n")}


def reference(text: str) -> dict:
    """A collapsed reference solution, tagged so tools can find it."""
    return code(text, tags=["reference"], hidden=True)


def write(course: str, tier: int, cells: list[dict], filename: str = "notebook.ipynb") -> Path:
    """Write ``notebooks/<course>/<filename>`` with numbered cell ids and clean outputs."""
    for index, cell in enumerate(cells, start=1):
        cell["id"] = f"cell-{index}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python"},
            "language_info": {"name": "python"},
            "furina": {"course": course, "tier": tier},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = REPO / "notebooks" / course / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


HOW_TO = """### How to work through this notebook

Run the cells from top to bottom. When you reach a **✍️ Your turn** cell, type the function yourself and then run the check cell beneath it:

- ✅ means your function matches the reference, and from then on the notebook runs **your** code;
- ✍️ means you have not written it yet, and ❌ means it does not match yet. In both cases the notebook quietly uses a hidden reference version, so you can always keep going and come back later.

Each reference solution sits in a collapsed cell just above the function you type. Open it only when you are stuck."""


PRACTICE = '''
def _close(got, want, atol):
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(
            _close(got[key], want[key], atol) for key in want
        )
    if isinstance(want, (list, tuple)):
        return isinstance(got, (list, tuple)) and len(got) == len(want) and all(
            _close(g, w, atol) for g, w in zip(got, want)
        )
    if isinstance(want, (str, bool)) or want is None:
        return got == want
    # Text is never a number: "3" must not pass for 3, nor an array of digit strings for numbers.
    if isinstance(got, (str, bytes)) or np.asarray(got).dtype.kind in "US" and np.asarray(want).dtype.kind not in "US":
        return False
    try:
        got_array, want_array = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    except (TypeError, ValueError):
        return got == want
    return got_array.shape == want_array.shape and np.allclose(got_array, want_array, atol=atol, equal_nan=True)


def _short(value):
    if isinstance(value, tuple):
        return "(" + ", ".join(_short(item) for item in value) + ")"
    if isinstance(value, np.ndarray):
        text = np.array2string(value, precision=4, threshold=8, separator=", ").replace("\\n", "")
    else:
        text = repr(value)
    return text if len(text) < 120 else text[:117] + "..."


def practice(name, yours, reference, cases, atol=1e-6):
    """Check your function against the reference on a few inputs.

    Returns the function the rest of the notebook should use: yours once it
    matches, otherwise the reference -- so you can always keep going.
    """
    try:
        for args in cases:
            got, want = yours(*args), reference(*args)
            if not _close(got, want, atol):
                print(f"❌ {name}: for input {_short(args)}")
                print(f"   you returned {_short(got)}")
                print(f"   expected     {_short(want)}")
                print(f"   The rest of the notebook uses the reference {name} until yours matches.")
                return reference
    except NotImplementedError:
        print(f"✍️  {name}: not written yet. Type it in the cell above and run this cell again.")
        print("   Until then the rest of the notebook uses the reference version.")
        return reference
    except Exception as error:  # a typo in the learner's code must not stop the lesson
        print(f"❌ {name} raised {type(error).__name__}: {error}")
        print(f"   The rest of the notebook uses the reference {name} until yours runs.")
        return reference
    print(f"✅ {name}: matches the reference on {len(cases)} test case{'s' if len(cases) != 1 else ''}. From here on the notebook runs YOUR {name}.")
    return yours
'''


def your_turn(name: str, spec: str, hint: str = "") -> dict:
    hint_text = f"\n\n{hint}" if hint else ""
    return md(
        f"### ✍️ Your turn: `{name}`\n\n{spec}{hint_text}\n\n"
        "*Type it rather than pasting it: typing is how the details sink in.* The reference solution is in the "
        "collapsed cell below; open it only if you are stuck."
    )

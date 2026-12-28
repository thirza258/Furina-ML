"""Execute an Academy notebook and print its text outputs.

Usage (with the notebook environment's Python, see docs/academy-rollout-status.md):

    python tools/academy/run_notebook.py notebooks/<course>/build_from_scratch.ipynb
    python tools/academy/run_notebook.py notebooks/<course>/build_from_scratch.ipynb --solved

``--solved`` replaces every ✍️ stub (a cell containing both
``# ✍️ Your code here`` and ``raise NotImplementedError``) with
``<name> = <name>_reference``, so every ``practice`` check should print ✅.
The notebook file is never modified.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> int:
    path = Path(sys.argv[1]).resolve()
    solved = "--solved" in sys.argv
    notebook = nbformat.read(path, as_version=4)
    if solved:
        for cell in notebook.cells:
            if cell.cell_type == "code" and "raise NotImplementedError" in cell.source and "✍️ Your code here" in cell.source:
                name = re.search(r"^(?:def|class) (\w+)", cell.source, re.M).group(1)
                cell.source = f"{name} = {name}_reference"
    client = NotebookClient(notebook, timeout=300, kernel_name="python", resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    for index, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type != "code":
            continue
        texts = []
        for output in cell.get("outputs", []):
            kind = output.get("output_type")
            if kind == "stream":
                texts.append(output["text"])
            elif kind in ("execute_result", "display_data"):
                data = output.get("data", {})
                if "text/plain" in data and "image/png" not in data:
                    texts.append(data["text/plain"])
            elif kind == "error":
                texts.append(f"ERROR {output['ename']}: {output['evalue']}")
        if texts:
            print(f"--- cell {index}")
            print("".join(texts)[:1500].rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())

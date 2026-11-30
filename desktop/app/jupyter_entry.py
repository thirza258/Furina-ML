"""Run the bundled Jupyter server or an IPython kernel instead of the desktop UI.

The desktop app starts its own local Jupyter server as a child process. From a
source checkout that child is ``python -m notebook``; in a packaged build there
is no separate Python interpreter, so the application executable starts itself
with one of these arguments and this module takes over before PyQt6 or the UI
are imported:

``--furina-jupyter-server [args]``
    the Jupyter Notebook server (notebook 7 on jupyter_server);
``-m ipykernel_launcher [args]`` or ``--furina-kernel [args]``
    an IPython kernel, which is how jupyter_client launches the kernelspecs the
    desktop writes for the bundled interpreter.

Keep this module free of ``app`` imports: it runs in every kernel process.
"""

from __future__ import annotations

import sys

SERVER_FLAG = "--furina-jupyter-server"
KERNEL_FLAG = "--furina-kernel"


def _run_server(args: list[str]) -> int:
    from notebook.app import JupyterNotebookApp

    JupyterNotebookApp.launch_instance(argv=args)
    return 0


def _run_kernel(args: list[str]) -> int:
    from ipykernel import kernelapp

    # ipykernel parses sys.argv for some options; make it look like a normal launch.
    sys.argv = ["ipykernel_launcher", *args]
    kernelapp.launch_new_instance(argv=args)
    return 0


def maybe_dispatch(argv: list[str] | None = None) -> int | None:
    """Return an exit code when argv asked for a Jupyter process, otherwise None."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return None
    if args[0] == SERVER_FLAG:
        return _run_server(args[1:])
    if args[0] == KERNEL_FLAG:
        return _run_kernel(args[1:])
    if args[:2] == ["-m", "ipykernel_launcher"] or args[:2] == ["-m", "ipykernel"]:
        return _run_kernel(args[2:])
    return None

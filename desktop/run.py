"""Development launcher for Furina-ML Desktop.

``python desktop/run.py`` works from a source checkout without installing the
project. The packaged application calls ``app.main.main`` directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

DESKTOP_ROOT = Path(__file__).resolve().parent
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

if __name__ == "__main__":
    # The packaged executable doubles as the local Jupyter server and its
    # kernels; dispatch before importing PyQt6 or any part of the UI.
    from app.jupyter_entry import maybe_dispatch  # noqa: E402

    dispatched = maybe_dispatch()
    if dispatched is not None:
        raise SystemExit(dispatched)

    from app.main import main  # noqa: E402

    raise SystemExit(main())

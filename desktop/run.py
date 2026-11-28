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

from app.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

"""Stamp the desktop version from a release tag.

Used by the release workflow so the About dialog, config and installers all
agree. The file is rewritten before PyInstaller runs.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: set_version.py <version>", file=sys.stderr)
        return 2
    version = argv[1].strip().lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", version):
        print(f"refusing invalid version: {version!r}", file=sys.stderr)
        return 2
    path = Path(__file__).resolve().parents[1] / "app" / "version.py"
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'APP_VERSION = "[^"]+"', f'APP_VERSION = "{version}"', text, count=1
    )
    if count != 1:
        print("could not find APP_VERSION in version.py", file=sys.stderr)
        return 1
    path.write_text(updated, encoding="utf-8")
    print(f"desktop version set to {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
"""Generate the Furina-ML desktop icon as a PNG (stdlib only).

The release workflow converts this PNG to .ico on Windows and .icns on macOS
with the platform tools. Keeping the generator dependency-free means the icon
can be regenerated on any machine.
"""

from __future__ import annotations

import argparse
import math
import struct
import zlib
from pathlib import Path

BACKGROUND_TOP = (18, 53, 39)
BACKGROUND_BOTTOM = (7, 18, 27)
ACCENT = (61, 220, 151)
GOLD = (243, 185, 95)


def _rounded_rect(x: float, y: float, size: float, radius: float) -> float:
    """Signed distance from a point to a rounded square centred on *size*."""
    cx = cy = size / 2
    dx = abs(x - cx) - (size / 2 - radius)
    dy = abs(y - cy) - (size / 2 - radius)
    outside = math.hypot(max(dx, 0), max(dy, 0))
    inside = min(max(dx, dy), 0)
    return outside + inside - radius


def _segment_distance(px, py, ax, ay, bx, by) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    length = vx * vx + vy * vy
    t = 0.0 if length == 0 else max(0.0, min(1.0, (wx * vx + wy * vy) / length))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _blend(base, color, alpha: float):
    alpha = max(0.0, min(1.0, alpha))
    return tuple(round(base[i] * (1 - alpha) + color[i] * alpha) for i in range(3))


def render(size: int = 2048) -> list[list[tuple[int, int, int, int]]]:
    rows: list[list[tuple[int, int, int, int]]] = []
    margin = size * 0.025
    box = size - margin * 2
    radius = box * 0.235
    stroke = max(1.5, size * 0.007)
    left = size * 0.335
    top = size * 0.255
    bottom = size * 0.745
    middle = (top + bottom) * 0.5
    f_right = size * 0.655
    f_mid_right = size * 0.585
    line_width = size * 0.072
    dot = (size * 0.685, size * 0.415, size * 0.042)
    for y in range(size):
        row = []
        for x in range(size):
            px, py = x + 0.5, y + 0.5
            distance = _rounded_rect(px, py, size, radius)
            if distance > 0:
                row.append((0, 0, 0, 0))
                continue
            t = (px * 0.35 + py * 0.65) / size
            colour = _blend(BACKGROUND_TOP, BACKGROUND_BOTTOM, t)
            edge = max(0.0, 1.0 - abs(distance) / stroke)
            if edge:
                colour = _blend(colour, ACCENT, 0.85 * edge)
            shape_distance = min(
                _segment_distance(px, py, left, top, left, bottom),
                _segment_distance(px, py, left, top, f_right, top),
                _segment_distance(px, py, left, middle, f_mid_right, middle),
            )
            if shape_distance < line_width * 0.5:
                colour = _blend(colour, ACCENT, 0.97)
            dot_distance = math.hypot(px - dot[0], py - dot[1])
            if dot_distance < dot[2]:
                colour = _blend(colour, GOLD, 0.96)
            row.append((*colour, 255))
        rows.append(row)
    return rows


def downsample(rows, factor: int, size: int):
    output = []
    for y in range(0, size, factor):
        row = []
        for x in range(0, size, factor):
            r = g = b = a = 0
            for dy in range(factor):
                for dx in range(factor):
                    pixel = rows[y + dy][x + dx]
                    alpha = pixel[3]
                    r += pixel[0] * alpha
                    g += pixel[1] * alpha
                    b += pixel[2] * alpha
                    a += alpha
            count = factor * factor
            if a:
                row.append((r // a, g // a, b // a, a // count))
            else:
                row.append((0, 0, 0, 0))
        output.append(row)
    return output


def write_png(path: Path, rows) -> None:
    height = len(rows)
    width = len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)
        for r, g, b, a in row:
            raw.extend((r, g, b, a))
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def write_ico(path: Path, png_path: Path) -> bool:
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        return False
    image = Image.open(png_path)
    image.save(
        path,
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "resources" / "icons" / "app.png",
    )
    parser.add_argument("--ico", action="store_true", help="Also write app.ico (needs Pillow).")
    args = parser.parse_args()
    supersampled = render(2048)
    rows = downsample(supersampled, 4, 2048)
    write_png(args.output, rows)
    print(f"wrote {args.output}")
    if args.ico:
        ico_path = args.output.with_suffix(".ico")
        print("wrote" if write_ico(ico_path, args.output) else "Pillow unavailable; skipped", ico_path)


if __name__ == "__main__":
    main()
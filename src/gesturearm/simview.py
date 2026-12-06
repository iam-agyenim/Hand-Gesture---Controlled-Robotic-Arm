"""A simple 2D view of the arm, drawn with numpy only (no OpenCV needed).

Left panel: top view, base yaw (pan joint). Middle: side view, shoulder (lift
joint). Right: palm-roll joint as a dial. Grey wedges show the allowed safety
window, the blue line is the commanded angle, the white line the measured
(simulated) angle. It is a schematic, not a kinematic model of the xArm.
"""

from __future__ import annotations

import math
import struct
import zlib
from typing import Sequence

import numpy as np

PANEL = 240
BG = (24, 24, 28)
WEDGE = (60, 60, 70)
MEASURED = (235, 235, 235)
COMMAND = (80, 160, 255)
TEXT_BAR = (90, 200, 120)


def _line(img: np.ndarray, p0, p1, color, width: int = 2) -> None:
    (x0, y0), (x1, y1) = p0, p1
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    h, w = img.shape[:2]
    r = width // 2
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            xi = np.clip(np.round(xs + dx).astype(int), 0, w - 1)
            yi = np.clip(np.round(ys + dy).astype(int), 0, h - 1)
            img[yi, xi] = color


def _wedge(img, center, radius, a_lo_deg, a_hi_deg, color) -> None:
    for a in np.linspace(a_lo_deg, a_hi_deg, max(2, int(abs(a_hi_deg - a_lo_deg)) * 2)):
        _line(img, center, _polar(center, radius, a), color, width=1)


def _polar(center, radius, angle_deg):
    a = math.radians(angle_deg)
    return (center[0] + radius * math.sin(a), center[1] - radius * math.cos(a))


def render(
    measured: Sequence[float],
    commanded: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    joints: tuple[int, int, int],
    engaged: bool = False,
) -> np.ndarray:
    """Return an (H, W, 3) uint8 RGB image. ``joints`` = 1-based (pan, lift, roll); 0 = unused."""
    img = np.zeros((PANEL, PANEL * 3, 3), dtype=np.uint8)
    img[:] = BG
    radius = PANEL * 0.4
    for k, j in enumerate(joints):
        if not j:
            continue
        i = j - 1
        c = (PANEL * k + PANEL / 2, PANEL / 2 if k != 1 else PANEL * 0.8)
        # Lift is drawn from a low pivot, 0 deg = straight up, like a shoulder.
        _wedge(img, c, radius, lo[i], hi[i], WEDGE)
        _line(img, c, _polar(c, radius, commanded[i]), COMMAND, width=3)
        _line(img, c, _polar(c, radius * 0.9, measured[i]), MEASURED, width=2)
    if engaged:
        img[:6, :] = TEXT_BAR
    return img


def save_png(path: str, rgb: np.ndarray) -> None:
    """Write an RGB uint8 array as PNG using only the standard library."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)

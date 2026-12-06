"""Synthetic hand landmarks for tests, eval fixtures and the headless demo.

Everything here is generated, not recorded. Numbers computed from it describe
the code's behaviour on made-up input only and must never be reported as
camera or robot results.

The hand is a flat 2D model: a palm of five base points and four fingers of
three segments each. ``curl`` in [0, 1] bends every finger joint by up to 90
degrees toward the palm (0 = open hand, 1 = fist).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .landmarks import Hand, Observation

# Finger base directions (degrees from "up") and MCP offsets for index..pinky.
_FINGER_ANGLES = (-24.0, -8.0, 8.0, 24.0)
_MCP_DIST = (0.95, 1.0, 0.95, 0.88)
_SEGMENTS = (0.45, 0.28, 0.22)  # proximal, middle, distal phalanx (in palm units)


def make_hand(
    center=(0.5, 0.5),
    curl: float = 0.0,
    roll_deg: float = 0.0,
    scale: float = 0.08,
    handedness: str = "Right",
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Hand:
    """Build a 21-landmark hand. ``center`` is roughly the palm centre (normalised image coords)."""
    pts = np.zeros((21, 3))
    # Local frame: wrist at origin, fingers pointing up (-y in image coords).
    local = np.zeros((21, 2))
    for k, (ang, dist) in enumerate(zip(_FINGER_ANGLES, _MCP_DIST)):
        mcp_i = 5 + 4 * k
        a = math.radians(ang)
        mcp = np.array([math.sin(a) * dist * 0.55, -math.cos(a) * dist])
        local[mcp_i] = mcp
        p = mcp
        bend = math.radians(100.0 * curl)
        for s, seg in enumerate(_SEGMENTS):
            # Each joint bends `bend` further toward the palm. Seen from the
            # camera the finger folds along its own axis, so the projected
            # step shrinks with cos(total bend) and points back toward the
            # wrist once the total bend passes 90 degrees.
            step = seg * math.cos(bend * (s + 1))
            p = p + np.array([math.sin(a) * step, -math.cos(a) * step])
            local[mcp_i + 1 + s] = p
    # Thumb: points out to the side, curls in with the rest.
    t_dir = math.radians(-60.0)  # thumb heading
    base = np.array([-0.35, -0.25])
    local[1] = base
    for s in range(3):
        step = 0.3 * math.cos(math.radians(70.0 * curl) * (s + 1))
        base = base + np.array([math.sin(t_dir) * step, -math.cos(t_dir) * step])
        local[2 + s] = base
    # Centre the palm, scale, rotate, translate.
    palm_idx = [0, 5, 9, 13, 17]
    local -= local[palm_idx].mean(axis=0)
    r = math.radians(roll_deg)
    rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    # Build so that at roll 0 the pinky->index vector points along +x.
    local[:, 0] *= -1
    xy = (local * scale) @ rot.T + np.asarray(center, dtype=float)
    pts[:, :2] = xy
    if noise > 0:
        rng = rng or np.random.default_rng()
        pts[:, :2] += rng.normal(0.0, noise, size=(21, 2))
    return Hand(pts, handedness)


@dataclass
class Segment:
    """A piece of a scripted scenario."""

    duration: float
    label: str                  # ground-truth gesture: "open", "fist", "none", "two"
    start: tuple = (0.5, 0.5)   # palm centre at the start
    end: tuple | None = None    # palm centre at the end (None = stay)
    roll: tuple = (0.0, 0.0)    # palm roll start/end, degrees


DEMO_SCRIPT: tuple[Segment, ...] = (
    Segment(0.5, "none"),
    Segment(1.0, "open", (0.5, 0.5)),                      # clutch in
    Segment(2.0, "open", (0.5, 0.5), (0.7, 0.4)),          # move right and up
    Segment(1.0, "open", (0.7, 0.4), (0.7, 0.4), (0, 30)), # roll the palm
    Segment(1.0, "open", (0.7, 0.4), (0.7, 0.4), (30, 0)), # and back
    Segment(1.0, "fist", (0.7, 0.4)),                       # clutch out
    Segment(1.5, "fist", (0.7, 0.4), (0.5, 0.5)),          # reposition: arm must not move
    Segment(1.0, "open", (0.5, 0.5)),                      # clutch in again
    Segment(1.5, "open", (0.5, 0.5), (0.35, 0.55)),        # move left
    Segment(0.6, "two", (0.4, 0.5)),                       # two hands -> stop
    Segment(1.0, "open", (0.4, 0.5), (0.6, 0.5)),          # still stopped until resume
)


def scenario(
    script=DEMO_SCRIPT,
    fps: float = 30.0,
    noise: float = 0.002,
    seed: int = 0,
) -> Iterator[tuple[Observation, str]]:
    """Yield (observation, ground-truth label) at ``fps`` for a scripted session."""
    rng = np.random.default_rng(seed)
    t = 0.0
    dt = 1.0 / fps
    for seg in script:
        n = max(1, int(round(seg.duration * fps)))
        end = seg.end or seg.start
        for i in range(n):
            u = i / max(1, n - 1)
            c = (seg.start[0] + u * (end[0] - seg.start[0]), seg.start[1] + u * (end[1] - seg.start[1]))
            roll = seg.roll[0] + u * (seg.roll[1] - seg.roll[0])
            hands = []
            if seg.label in ("open", "fist"):
                curl = 0.0 if seg.label == "open" else 1.0
                hands = [make_hand(c, curl=curl, roll_deg=roll, noise=noise, rng=rng)]
            elif seg.label == "two":
                hands = [
                    make_hand(c, curl=0.0, noise=noise, rng=rng, handedness="Right"),
                    make_hand((1 - c[0], c[1]), curl=0.0, noise=noise, rng=rng, handedness="Left"),
                ]
            yield Observation(round(t, 6), hands), seg.label
            t += dt

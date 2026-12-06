"""Hand landmark data types.

MediaPipe Hands returns 21 landmarks per hand in normalised image coordinates
(x, y in [0, 1], y pointing down; z is relative depth). The index layout below
is MediaPipe's documented HandLandmark enum, written out here so the core
logic (filters, gestures, controller, tests) does not need MediaPipe installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21

# (mcp, tip) for the four non-thumb fingers, used by the gesture classifier.
FINGERS = {
    "index": (INDEX_MCP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_TIP),
}

PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)


@dataclass
class Hand:
    """One detected hand: (21, 3) landmark array plus MediaPipe's handedness label."""

    points: np.ndarray
    handedness: str = "Unknown"  # "Left" / "Right" as reported by MediaPipe
    score: float = 1.0

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"expected (21, 3) landmarks, got {self.points.shape}")

    def palm_center(self) -> np.ndarray:
        """Mean of wrist and the four MCP joints (x, y). Steadier than the wrist alone."""
        return self.points[list(PALM_POINTS), :2].mean(axis=0)

    def roll_deg(self) -> float:
        """In-image rotation of the palm: angle of the pinky-MCP -> index-MCP vector.

        Same idea as legacy/rotation.py, but returned in degrees in (-180, 180].
        """
        d = self.points[INDEX_MCP, :2] - self.points[PINKY_MCP, :2]
        return float(np.degrees(np.arctan2(d[1], d[0])))

    def scale(self) -> float:
        """Wrist -> middle-MCP distance, used to make thresholds scale invariant."""
        return float(np.linalg.norm(self.points[MIDDLE_MCP, :2] - self.points[WRIST, :2]))


@dataclass
class Observation:
    """Everything the controller needs from one camera frame."""

    t: float  # seconds, monotonic
    hands: list[Hand] = field(default_factory=list)

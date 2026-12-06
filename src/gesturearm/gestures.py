"""Gesture recognition with hysteresis and debouncing.

Feature: for each non-thumb finger, ``|tip - wrist| / |mcp - wrist|``. This is
about 1.8-2.0 for a straight finger and below ~1.1 for a curled one, and it
does not depend on how far the hand is from the camera or how it is rotated.
(The 2024 code compared tip.y with pip.y, which breaks as soon as the hand
tilts sideways.)

Two layers keep the output stable:

* **Hysteresis per finger.** A finger switches to "extended" only above
  ``extend_on`` and back to "curled" only below ``extend_off``. Noise around a
  single threshold cannot make it flicker.
* **Debounce per gesture.** A new gesture is reported only after it has been
  seen ``confirm_frames`` frames in a row.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from .config import GestureConfig
from .landmarks import FINGERS, WRIST, Hand


class Gesture(str, Enum):
    NONE = "none"        # no hand
    OPEN = "open"        # >= 3 of 4 fingers extended
    FIST = "fist"        # <= 1 finger extended
    UNKNOWN = "unknown"  # anything in between


def finger_ratios(hand: Hand) -> dict[str, float]:
    p = hand.points[:, :2]
    out = {}
    for name, (mcp, tip) in FINGERS.items():
        base = np.linalg.norm(p[mcp] - p[WRIST])
        out[name] = float(np.linalg.norm(p[tip] - p[WRIST]) / base) if base > 1e-9 else 0.0
    return out


def classify_from_extended(n_extended: int) -> Gesture:
    if n_extended >= 3:
        return Gesture.OPEN
    if n_extended <= 1:
        return Gesture.FIST
    return Gesture.UNKNOWN


class GestureClassifier:
    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.extended: dict[str, bool] | None = None
        self.raw = Gesture.NONE        # this frame's gesture after finger hysteresis
        self.stable = Gesture.NONE     # debounced output
        self._candidate: Gesture | None = None
        self._count = 0

    def update(self, hand: Hand | None) -> Gesture:
        if hand is None:
            self.reset()
            return self.stable
        ratios = finger_ratios(hand)
        on, off = self.cfg.extend_on, self.cfg.extend_off
        if self.extended is None:
            # First frame of a new hand: no history, so split at the middle of the band.
            mid = 0.5 * (on + off)
            self.extended = {k: r > mid for k, r in ratios.items()}
        else:
            for k, r in ratios.items():
                if not self.extended[k] and r > on:
                    self.extended[k] = True
                elif self.extended[k] and r < off:
                    self.extended[k] = False
        self.raw = classify_from_extended(sum(self.extended.values()))

        if self.raw == self.stable:
            self._candidate, self._count = None, 0
        elif self.raw == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = self.raw, 1
        if self._candidate is not None and self._count >= self.cfg.confirm_frames:
            self.stable = self._candidate
            self._candidate, self._count = None, 0
        return self.stable

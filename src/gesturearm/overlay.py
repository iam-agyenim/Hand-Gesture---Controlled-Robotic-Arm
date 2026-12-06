"""On-screen overlay (OpenCV). Shows state, gesture, clutch, joints and limits."""

from __future__ import annotations

import numpy as np

from .controller import State, Status
from .landmarks import Hand

STATE_COLORS = {  # BGR
    State.DISENGAGED: (0, 200, 255),
    State.ENGAGED: (0, 200, 0),
    State.STOPPED: (0, 0, 255),
    State.ESTOP: (0, 0, 180),
}

_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
          (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_hand(cv2, img, hand: Hand, color=(255, 255, 255)) -> None:
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in hand.points[:, :2]]
    for a, b in _BONES:
        cv2.line(img, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(img, p, 3, color, -1)


def draw_overlay(cv2, img, st: Status, joints_cmd, lo, hi, driven: tuple[int, int, int],
                 is_real: bool, fps: float) -> np.ndarray:
    color = STATE_COLORS.get(st.state, (255, 255, 255))
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 70), (0, 0, 0), -1)
    mode = "REAL xArm" if is_real else "SIMULATION"
    cv2.putText(img, f"{st.state.value.upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(img, f"gesture: {st.gesture.value} (raw {st.raw_gesture.value})  hands: {st.n_hands}",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(img, f"{mode}  {fps:4.1f} fps", (w - 260, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255) if is_real else (200, 200, 200), 2)
    if st.note:
        cv2.putText(img, st.note, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, "open palm = engage | fist = release | two hands = stop | space stop | r resume | e E-STOP | q quit",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    # One bar per driven joint: grey = allowed window, marker = commanded angle.
    for k, (name, j) in enumerate(zip(("pan", "lift", "roll"), driven)):
        if not j:
            continue
        i = j - 1
        x0, y0, bw = w - 260, 50 + 28 * (k + 1), 220
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + 10), (90, 90, 90), -1)
        span = max(hi[i] - lo[i], 1e-6)
        u = (joints_cmd[i] - lo[i]) / span
        cv2.rectangle(img, (x0 + int(u * bw) - 2, y0 - 4), (x0 + int(u * bw) + 2, y0 + 14), color, -1)
        cv2.putText(img, f"J{j} {name} {joints_cmd[i]:6.1f}", (x0 - 0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (230, 230, 230), 1)
    return img

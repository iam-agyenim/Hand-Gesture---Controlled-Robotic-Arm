"""Camera capture + MediaPipe Hands. Only imported in live camera mode.

Uses the MediaPipe "solutions" Hands API (mediapipe 0.10.x), the same API the
2024 scripts used, so no extra model file has to be downloaded.
"""

from __future__ import annotations

import time

import numpy as np

from .config import CameraConfig, TrackingConfig
from .landmarks import Hand, Observation


class CameraHandSource:
    """Iterates over (Observation, BGR image, timings) from a webcam."""

    def __init__(self, cam: CameraConfig, trk: TrackingConfig):
        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise SystemExit(
                "Live mode needs OpenCV and MediaPipe: pip install -e '.[vision]'\n"
                "(Use --synthetic or --replay to run without a camera.)"
            ) from exc
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
            raise SystemExit("This mediapipe build has no mp.solutions.hands; install mediapipe>=0.10,<0.11")
        self.cv2 = cv2
        self.mp = mp
        self.cfg = cam
        self.cap = cv2.VideoCapture(cam.index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera {cam.index}")
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=trk.max_num_hands,
            min_detection_confidence=trk.min_detection_confidence,
            min_tracking_confidence=trk.min_tracking_confidence,
        )

    def __iter__(self):
        cv2 = self.cv2
        while self.cap.isOpened():
            ok, frame = self.cap.read()
            t_capture = time.monotonic()
            if not ok:
                continue
            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)
            t_tracked = time.monotonic()
            hands = []
            if res.multi_hand_landmarks:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
                    c = hd.classification[0]
                    hands.append(Hand(pts, c.label, float(c.score)))
            yield Observation(t_capture, hands), frame, {"t_capture": t_capture, "t_tracked": t_tracked}

    def close(self) -> None:
        self.hands.close()
        self.cap.release()

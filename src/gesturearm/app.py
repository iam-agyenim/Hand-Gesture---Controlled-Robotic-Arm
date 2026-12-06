"""Main loop: source -> One Euro filter -> controller -> safe arm -> overlay/log."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from . import simview
from .arms.sim import SimArm
from .config import Config
from .controller import Controller, State, Status
from .filters import LandmarkSmoother
from .landmarks import Observation
from .safety import SafeArm
from .telemetry import SessionLog

log = logging.getLogger(__name__)


@dataclass
class Frame:
    obs: Observation
    image: np.ndarray | None = None       # BGR camera image, if any
    timings: dict | None = None
    label: str | None = None              # ground-truth gesture label, if known


def frames_from_pairs(pairs: Iterable[tuple[Observation, str | None]]) -> Iterator[Frame]:
    for obs, label in pairs:
        yield Frame(obs, None, {"t_capture": obs.t, "t_tracked": obs.t}, label)


@dataclass
class RunSummary:
    frames: int
    commands_sent: int
    final_state: str
    final_command: list[float]
    events: list[tuple[float, str]]


class ReplayClock:
    """A clock driven by the data's timestamps, so replays are deterministic."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def run(
    cfg: Config,
    frames: Iterable[Frame],
    arm: SafeArm,
    *,
    show: bool = False,
    log_path: str | None = None,
    snapshot_path: str | None = None,
    replay_clock: ReplayClock | None = None,
    realtime: bool = False,
    max_frames: int | None = None,
    label: str | None = None,
    meta: dict | None = None,
) -> RunSummary:
    controller = Controller(cfg, arm)
    smoother = LandmarkSmoother(cfg.filter.min_cutoff, cfg.filter.beta, cfg.filter.d_cutoff) if cfg.filter.enabled else None
    session = SessionLog(log_path, meta or {}) if log_path else None
    driven = (cfg.control.pan_joint, cfg.control.lift_joint, cfg.control.roll_joint)
    cv2 = None
    if show:
        try:
            import cv2  # noqa: F811
        except ImportError:
            raise SystemExit("Windows need OpenCV: pip install -e '.[vision]' (or run with --headless)")

    n = sent = 0
    events: list[tuple[float, str]] = []
    fps, t_prev, wall_start, data_start = 0.0, None, time.monotonic(), None
    st: Status | None = None
    try:
        for fr in frames:
            if replay_clock is not None:
                replay_clock.now = fr.obs.t
            if realtime and fr.image is None:  # pace replays to their own timestamps
                data_start = fr.obs.t if data_start is None else data_start
                delay = (fr.obs.t - data_start) - (time.monotonic() - wall_start)
                if delay > 0:
                    time.sleep(delay)

            filtered = smoother(fr.obs) if smoother else fr.obs
            st = controller.step(filtered)
            timings = dict(fr.timings or {})
            timings["t_done"] = time.monotonic() if fr.image is not None else fr.obs.t
            if isinstance(arm.backend, SimArm):
                arm.backend.update(fr.obs.t if replay_clock is not None else None)
            measured = arm.read_joints()
            sent += int(bool(st.result and st.result.sent))
            events += [(st.t, e) for e in st.events]
            if session:
                session.write(fr.obs, filtered, st, timings, arm.last_command, measured, fr.label or label)

            if t_prev is not None and fr.obs.t > t_prev:
                fps = 0.9 * fps + 0.1 * (1.0 / (fr.obs.t - t_prev)) if fps else 1.0 / (fr.obs.t - t_prev)
            t_prev = fr.obs.t

            if show:
                key = _show(cv2, cfg, fr, filtered, st, arm, measured, driven, fps)
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    controller.manual_stop("space pressed")
                elif key == ord("r"):
                    controller.resume()
                elif key == ord("e"):
                    controller.emergency_stop("e pressed")
            n += 1
            if max_frames and n >= max_frames:
                break
    finally:
        if snapshot_path:
            simview.save_png(snapshot_path, simview.render(
                arm.read_joints(), arm.last_command, arm.limits.lo, arm.limits.hi, driven,
                engaged=bool(st and st.state == State.ENGAGED)))
        if session:
            session.close()
        if cv2 is not None:
            cv2.destroyAllWindows()
    return RunSummary(n, sent, st.state.value if st else "none", arm.last_command.tolist(), events)


def _show(cv2, cfg, fr: Frame, filtered: Observation, st: Status, arm: SafeArm, measured, driven, fps) -> int:
    from .overlay import draw_hand, draw_overlay

    img = fr.image.copy() if fr.image is not None else np.full((cfg.camera.height // 2, cfg.camera.width // 2, 3), 30, np.uint8)
    for h in fr.obs.hands:
        draw_hand(cv2, img, h, (120, 120, 120))       # raw landmarks, grey
    for h in filtered.hands:
        draw_hand(cv2, img, h, (255, 255, 255))       # filtered landmarks, white
    draw_overlay(cv2, img, st, arm.last_command, arm.limits.lo, arm.limits.hi, driven, arm.is_real, fps)
    cv2.imshow("gesturearm - camera", img)
    view = simview.render(measured, arm.last_command, arm.limits.lo, arm.limits.hi, driven,
                          engaged=st.state == State.ENGAGED)
    view = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
    for k, name in enumerate(("pan", "lift", "roll")):
        if driven[k]:
            j = driven[k]
            cv2.putText(view, f"J{j} {name}: cmd {arm.last_command[j - 1]:.1f} / meas {measured[j - 1]:.1f}",
                        (simview.PANEL * k + 6, simview.PANEL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
    title = "gesturearm - real arm (measured)" if arm.is_real else "gesturearm - simulated arm"
    cv2.imshow(title, view)
    return cv2.waitKey(1) & 0xFF

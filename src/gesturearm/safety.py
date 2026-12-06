"""The safety layer. Every motion command, simulated or real, goes through here.

What it enforces, in order, on each call to :meth:`SafeArm.command`:

1. **Emergency stop / stop latch** - nothing is sent while stopped.
2. **Controller error** - if the arm reports an error, latch an e-stop.
3. **Rate limit** - at most ``command_rate_hz`` commands per second.
4. **Queue guard** - skip if the real controller already has queued moves.
5. **Joint limits** - clamp every joint into its allowed window.
6. **Speed limit** - each step is at most ``max_joint_speed / command_rate``
   degrees per joint, and the SDK is told to move no faster than
   ``max_joint_speed`` with acceleration ``max_joint_acc``.
7. **Deadband** - tiny steps are not sent.

Any exception from the backend triggers an emergency stop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .config import Config, SafetyConfig

log = logging.getLogger(__name__)


class SafetyError(RuntimeError):
    """Raised when it is not safe to start (e.g. arm outside the allowed window)."""


@dataclass
class JointLimits:
    lo: np.ndarray
    hi: np.ndarray

    def clamp(self, q: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lo, self.hi)

    def contains(self, q: Sequence[float], tol: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float)
        return bool(np.all(q >= self.lo - tol) and np.all(q <= self.hi + tol))


def limits_from_start(start_deg: Sequence[float], cfg: Config) -> JointLimits:
    """Allowed window: start pose +/- range for driven joints, intersected with
    the absolute limits. Joints that are not driven are locked at their start value.

    Refuses (raises :class:`SafetyError`) if a driven joint starts outside its
    absolute limits, because clamping would then pull the arm toward the limit.
    """
    n = cfg.arm.num_joints
    start = np.asarray(start_deg, dtype=float)[:n]
    if len(start) != n:
        raise SafetyError(f"expected {n} joint angles, got {len(start)}")
    absolute = np.asarray(cfg.safety.absolute_limits_deg[:n], dtype=float)
    lo = start.copy()
    hi = start.copy()
    c, r = cfg.control, cfg.safety.range_from_start_deg
    for name, joint in (("pan", c.pan_joint), ("lift", c.lift_joint), ("roll", c.roll_joint)):
        if not joint:
            continue
        i = joint - 1
        a_lo, a_hi = absolute[i]
        if not a_lo <= start[i] <= a_hi:
            raise SafetyError(
                f"J{joint} starts at {start[i]:.1f} deg, outside safety.absolute_limits_deg "
                f"[{a_lo}, {a_hi}]. Move the arm into range (e.g. with UFACTORY Studio) first."
            )
        span = float(r.get(name, 0.0))
        lo[i] = max(a_lo, start[i] - span)
        hi[i] = min(a_hi, start[i] + span)
    return JointLimits(lo, hi)


@dataclass
class CommandResult:
    sent: bool
    reason: str
    command: list[float] | None = None


class SafeArm:
    """Wraps an :class:`~gesturearm.arms.base.ArmInterface` and enforces the limits."""

    def __init__(
        self,
        backend,
        limits: JointLimits,
        safety: SafetyConfig,
        start_deg: Sequence[float],
        clock: Callable[[], float] = time.monotonic,
    ):
        self.backend = backend
        self.limits = limits
        self.cfg = safety
        self._clock = clock
        self.last_command = np.asarray(start_deg, dtype=float)[: backend.num_joints].copy()
        self._last_sent_t = -np.inf
        self.stopped = False
        self.estopped = False
        self.stop_reason = ""

    # -- properties -----------------------------------------------------
    @property
    def is_real(self) -> bool:
        return bool(getattr(self.backend, "is_real", False))

    @property
    def max_step_deg(self) -> float:
        """Largest per-joint change allowed in one command."""
        return self.cfg.max_joint_speed_deg_s / self.cfg.command_rate_hz

    # -- motion -----------------------------------------------------------
    def command(self, target_deg: Sequence[float], now: float | None = None) -> CommandResult:
        now = self._clock() if now is None else now
        if self.estopped:
            return CommandResult(False, "estop")
        if self.stopped:
            return CommandResult(False, "stopped")
        try:
            if self.backend.has_error:
                self.emergency_stop("controller reported an error")
                return CommandResult(False, "estop")
            if now - self._last_sent_t < 1.0 / self.cfg.command_rate_hz - 1e-6:
                return CommandResult(False, "rate_limited")
            if self.backend.queued_commands() > self.cfg.max_queued_commands:
                return CommandResult(False, "queue_full")

            target = self.limits.clamp(target_deg)
            step = np.clip(target - self.last_command, -self.max_step_deg, self.max_step_deg)
            if np.max(np.abs(step)) < self.cfg.deadband_deg:
                return CommandResult(False, "deadband")
            cmd = self.limits.clamp(self.last_command + step)

            code = self.backend.move_joints(
                cmd.tolist(), self.cfg.max_joint_speed_deg_s, self.cfg.max_joint_acc_deg_s2
            )
        except Exception as exc:  # any backend failure -> stop the arm
            log.exception("backend error, emergency stop")
            self.emergency_stop(f"backend exception: {exc}")
            return CommandResult(False, "estop")
        if code != 0:
            return CommandResult(False, f"backend_code_{code}")
        self.last_command = cmd
        self._last_sent_t = now
        return CommandResult(True, "sent", cmd.tolist())

    # -- stopping -----------------------------------------------------------
    def stop(self, reason: str) -> None:
        """Soft stop (e.g. two hands seen). Resumable with :meth:`resume`."""
        if self.estopped or self.stopped:
            return
        self.stopped = True
        self.stop_reason = reason
        log.warning("STOP: %s", reason)
        try:
            self.backend.stop()
        except Exception:
            log.exception("stop failed, escalating to emergency stop")
            self.emergency_stop(f"stop failed during: {reason}")

    def resume(self) -> bool:
        if self.estopped:
            return False
        if self.stopped:
            self.backend.resume()
            # Re-read where the arm actually is so the next step starts from there.
            self.last_command = np.asarray(self.backend.read_joints(), dtype=float)
            self.stopped = False
            self.stop_reason = ""
        return True

    def emergency_stop(self, reason: str) -> None:
        """Latched. The run must be restarted to move again."""
        if self.estopped:
            return
        self.estopped = True
        self.stop_reason = reason
        log.error("EMERGENCY STOP: %s", reason)
        try:
            self.backend.emergency_stop()
        except Exception:
            log.exception("backend emergency_stop raised")

    def read_joints(self) -> list[float]:
        return self.backend.read_joints()

    def close(self) -> None:
        try:
            self.stop("shutdown")
        finally:
            self.backend.close()

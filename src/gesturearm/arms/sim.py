"""A simulated xArm with the same interface as the real wrapper.

The model is deliberately simple: each joint moves toward its latest target at
the commanded speed (a velocity-limited first-order model, no dynamics). It
is good enough to check the control logic, limits and gestures without the
hardware, and it records every command so tests can inspect them.
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np

from .base import ArmInterface

# Codes returned by move_joints. 0 = accepted, like the xArm SDK's API code 0.
OK = 0
REFUSED_STOPPED = 1
REFUSED_ESTOP = 2


class SimArm(ArmInterface):
    is_real = False

    def __init__(self, start_deg: Sequence[float], clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._q = np.array(start_deg, dtype=float)
        self._target = self._q.copy()
        self._speed = 0.0
        self._t = clock()
        self.stopped = False
        self.estopped = False
        self.closed = False
        self.commands: list[tuple[float, list[float], float, float]] = []  # (t, angles, speed, acc)

    @property
    def num_joints(self) -> int:
        return len(self._q)

    def update(self, now: float | None = None) -> None:
        """Advance the simulation to ``now``."""
        now = self._clock() if now is None else now
        dt = max(0.0, now - self._t)
        self._t = now
        if self.stopped or self.estopped or self._speed <= 0:
            return
        step = self._speed * dt
        delta = self._target - self._q
        self._q += np.clip(delta, -step, step)

    def read_joints(self) -> list[float]:
        self.update()
        return self._q.tolist()

    def move_joints(self, angles_deg, speed_deg_s, acc_deg_s2) -> int:
        if self.estopped:
            return REFUSED_ESTOP
        if self.stopped:
            return REFUSED_STOPPED
        self.update()
        self._target = np.array(angles_deg, dtype=float)
        self._speed = float(speed_deg_s)
        self.commands.append((self._clock(), list(map(float, angles_deg)), float(speed_deg_s), float(acc_deg_s2)))
        return OK

    def queued_commands(self) -> int:
        return 0

    @property
    def has_error(self) -> bool:
        return False

    def stop(self) -> None:
        self.update()
        self.stopped = True
        self._target = self._q.copy()

    def resume(self) -> None:
        if not self.estopped:
            self.stopped = False

    def emergency_stop(self) -> None:
        self.update()
        self.estopped = True
        self._target = self._q.copy()

    def close(self) -> None:
        self.closed = True

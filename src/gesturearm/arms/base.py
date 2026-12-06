"""The interface both the simulated and the real arm implement.

All angles are joint angles in degrees, speeds in deg/s, accelerations in
deg/s^2. Nothing outside :mod:`gesturearm.safety` should call ``move_joints``
directly; the application only ever holds a :class:`gesturearm.safety.SafeArm`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class ArmInterface(ABC):
    is_real: bool = False

    @property
    @abstractmethod
    def num_joints(self) -> int: ...

    @abstractmethod
    def read_joints(self) -> list[float]:
        """Current joint angles, degrees, length ``num_joints``."""

    @abstractmethod
    def move_joints(self, angles_deg: Sequence[float], speed_deg_s: float, acc_deg_s2: float) -> int:
        """Start a non-blocking joint move. Returns 0 on success, non-zero on failure."""

    @abstractmethod
    def queued_commands(self) -> int:
        """How many motion commands are waiting in the controller (0 for the sim)."""

    @property
    @abstractmethod
    def has_error(self) -> bool: ...

    @abstractmethod
    def stop(self) -> None:
        """Stop motion; the arm stays powered and can be resumed."""

    @abstractmethod
    def resume(self) -> None:
        """Re-enable motion after :meth:`stop`."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Stop as fast as the hardware allows. Not resumable within this run."""

    @abstractmethod
    def close(self) -> None: ...

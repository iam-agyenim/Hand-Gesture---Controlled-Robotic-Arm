"""Arm backends. Use :func:`make_arm`; it always returns a :class:`SafeArm`."""

from __future__ import annotations

from ..config import Config
from ..safety import SafeArm, limits_from_start
from .base import ArmInterface
from .sim import SimArm


def make_arm(cfg: Config, *, real: bool = False, clock=None) -> SafeArm:
    """Build the arm wrapped in the safety layer.

    ``real=False`` (the default) gives a :class:`SimArm`. ``real=True`` is only
    passed by the CLI when the user typed ``--real``.
    """
    import time

    clock = clock or time.monotonic
    n = cfg.arm.num_joints
    if real:
        from .xarm_real import XArmReal

        backend: ArmInterface = XArmReal(cfg.arm.ip, n, confirm_real=True)
    else:
        backend = SimArm(cfg.arm.sim_start_deg[:n], clock=clock)
    try:
        start = backend.read_joints()
        limits = limits_from_start(start, cfg)
    except Exception:
        backend.close()
        raise
    return SafeArm(backend, limits, cfg.safety, start, clock=clock)


__all__ = ["ArmInterface", "SimArm", "SafeArm", "make_arm"]

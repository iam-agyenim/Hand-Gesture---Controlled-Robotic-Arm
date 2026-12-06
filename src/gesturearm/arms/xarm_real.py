"""Thin wrapper around the UFACTORY xArm Python SDK.

Every SDK call below was checked against the official source,
https://github.com/xArm-Developer/xArm-Python-SDK (version 1.18.12, commit
8f4cc84, file xarm/wrapper/xarm_api.py unless noted). Line numbers refer to
that commit.

Units: the SDK takes degrees unless ``is_radian=True``. We construct the API
with ``is_radian=False`` and also pass ``is_radian=False`` on every motion call,
so nothing depends on a default. (The 2024 scripts converted to radians but
left the SDK in degree mode, see docs/legacy-bugs.md.)

Do not import or construct this class anywhere except ``gesturearm.arms.make_arm``,
which only does so when the CLI was given ``--real``.
"""

from __future__ import annotations

from typing import Sequence

from .base import ArmInterface


class RealArmNotAllowed(RuntimeError):
    pass


class XArmReal(ArmInterface):
    is_real = True

    def __init__(self, ip: str, num_joints: int, *, confirm_real: bool = False):
        if not confirm_real:
            raise RealArmNotAllowed(
                "XArmReal is only created by make_arm(..., real=True), i.e. the --real CLI flag"
            )
        # Imported here so the SDK is optional for simulation, tests and CI.
        from xarm.wrapper import XArmAPI

        self._n = num_joints
        # XArmAPI(port=None, is_radian=False, do_not_open=False, **kwargs)  -- xarm_api.py:15
        # `port` is the controller IP address.
        self._arm = XArmAPI(ip, is_radian=False)
        # motion_enable(enable=True, servo_id=None)  -- xarm_api.py:1606
        self._arm.motion_enable(enable=True)
        # set_mode(mode=0): 0 = position control mode  -- xarm_api.py:1540
        self._arm.set_mode(0)
        # set_state(state=0): 0 = motion state, 3 = pause, 4 = stop  -- xarm_api.py:1526
        self._arm.set_state(state=0)

    @property
    def num_joints(self) -> int:
        return self._n

    def read_joints(self) -> list[float]:
        # get_servo_angle(servo_id=None, is_radian=None, is_real=False)
        # returns (code, angle list); only valid when code == 0  -- xarm_api.py:976
        code, angles = self._arm.get_servo_angle(is_radian=False)
        if code != 0:
            raise RuntimeError(f"get_servo_angle failed with code {code}")
        return [float(a) for a in angles[: self._n]]

    def move_joints(self, angles_deg: Sequence[float], speed_deg_s: float, acc_deg_s2: float) -> int:
        # set_servo_angle(servo_id=None, angle=None, speed=None, mvacc=None, mvtime=None,
        #                 relative=False, is_radian=None, wait=False, timeout=None, radius=None)
        #   angle: list, one value per joint (deg when is_radian=False)
        #   speed: deg/s when is_radian=False; mvacc: deg/s^2   -- xarm_api.py:993
        # The SDK itself caps speed at pi rad/s and mvacc at 20 rad/s^2
        # (xarm/x3/xarm.py:129-130); our own caps in safety.py are far lower.
        # wait=False: non-blocking, the command is queued in the controller.
        return self._arm.set_servo_angle(
            angle=[float(a) for a in angles_deg],
            speed=float(speed_deg_s),
            mvacc=float(acc_deg_s2),
            is_radian=False,
            wait=False,
        )

    def queued_commands(self) -> int:
        # get_cmdnum() returns (code, cmd_num), "the cmd count in cache"  -- xarm_api.py:1567
        code, num = self._arm.get_cmdnum()
        if code != 0:
            return 1_000_000  # unknown -> treat as full so nothing more is sent
        return int(num)

    @property
    def has_error(self) -> bool:
        # has_error: "Controller have an error or not"  -- xarm_api.py:548
        return bool(self._arm.has_error)

    def stop(self) -> None:
        # set_state(4) = stop state: stops motion and clears queued commands.
        self._arm.set_state(state=4)

    def resume(self) -> None:
        # The emergency_stop docstring (xarm_api.py:1895) describes recovery as
        # motion_enable(True) -> set_state(0); we also re-assert mode 0 in between.
        self._arm.motion_enable(enable=True)
        self._arm.set_mode(0)
        self._arm.set_state(state=0)

    def emergency_stop(self) -> None:
        # emergency_stop(): sends set_state(4) repeatedly until the state reads 4
        # (xarm/x3/xarm.py:1109). It does not clear errors.
        self._arm.emergency_stop()

    def close(self) -> None:
        try:
            self._arm.set_state(state=4)
        finally:
            # disconnect()  -- xarm_api.py:786
            self._arm.disconnect()

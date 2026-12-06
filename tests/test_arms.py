import inspect
import sys
import types

import pytest

from gesturearm.arms import make_arm
from gesturearm.arms.base import ArmInterface
from gesturearm.arms.sim import SimArm
from gesturearm.arms.xarm_real import RealArmNotAllowed, XArmReal


def test_make_arm_defaults_to_simulation(cfg):
    arm = make_arm(cfg)
    assert isinstance(arm.backend, SimArm) and not arm.is_real


def test_sim_and_real_share_the_interface():
    abstract = {n for n, v in inspect.getmembers(ArmInterface) if getattr(v, "__isabstractmethod__", False)}
    for cls in (SimArm, XArmReal):
        assert issubclass(cls, ArmInterface)
        assert not (abstract & set(getattr(cls, "__abstractmethods__", set())))


def test_sim_moves_at_commanded_speed(clock):
    sim = SimArm([0] * 7, clock=clock)
    sim.move_joints([10, 0, 0, 0, 0, 0, 0], 20.0, 100.0)
    clock.t = 0.25
    assert sim.read_joints()[0] == pytest.approx(5.0)
    clock.t = 1.0
    assert sim.read_joints()[0] == pytest.approx(10.0)


def test_sim_stop_holds_and_estop_refuses(clock):
    sim = SimArm([0] * 7, clock=clock)
    sim.move_joints([10] + [0] * 6, 10.0, 100.0)
    clock.t = 0.3
    sim.stop()
    clock.t = 2.0
    assert sim.read_joints()[0] == pytest.approx(3.0)
    assert sim.move_joints([0] * 7, 10, 100) != 0
    sim.resume()
    sim.emergency_stop()
    assert sim.move_joints([0] * 7, 10, 100) != 0
    sim.resume()
    assert sim.estopped  # e-stop is not cleared by resume


def test_real_arm_cannot_be_built_without_confirmation():
    with pytest.raises(RealArmNotAllowed):
        XArmReal("192.168.1.220", 7)


class FakeXArmAPI:
    """Records calls; signatures copied from xArm-Python-SDK 1.18.12 xarm/wrapper/xarm_api.py."""

    def __init__(self, port=None, is_radian=False, do_not_open=False, **kwargs):
        self.calls = [("__init__", (port,), {"is_radian": is_radian})]
        self.has_error = False

    def motion_enable(self, enable=True, servo_id=None):
        self.calls.append(("motion_enable", (), {"enable": enable}))
        return 0

    def set_mode(self, mode=0, detection_param=0):
        self.calls.append(("set_mode", (mode,), {}))
        return 0

    def set_state(self, state=0):
        self.calls.append(("set_state", (), {"state": state}))
        return 0

    def get_servo_angle(self, servo_id=None, is_radian=None, is_real=False):
        self.calls.append(("get_servo_angle", (), {"is_radian": is_radian}))
        return 0, [0.0] * 7

    def set_servo_angle(self, servo_id=None, angle=None, speed=None, mvacc=None, mvtime=None,
                        relative=False, is_radian=None, wait=False, timeout=None, radius=None, **kwargs):
        self.calls.append(("set_servo_angle", (), dict(angle=angle, speed=speed, mvacc=mvacc,
                                                       is_radian=is_radian, wait=wait)))
        return 0

    def get_cmdnum(self):
        return 0, 0

    def emergency_stop(self):
        self.calls.append(("emergency_stop", (), {}))

    def disconnect(self):
        self.calls.append(("disconnect", (), {}))


@pytest.fixture
def fake_sdk(monkeypatch):
    wrapper = types.ModuleType("xarm.wrapper")
    wrapper.XArmAPI = FakeXArmAPI
    pkg = types.ModuleType("xarm")
    pkg.wrapper = wrapper
    monkeypatch.setitem(sys.modules, "xarm", pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper)


def test_real_wrapper_uses_degrees_and_non_blocking_moves(fake_sdk):
    arm = XArmReal("10.0.0.1", 7, confirm_real=True)
    api = arm._arm
    assert api.calls[0] == ("__init__", ("10.0.0.1",), {"is_radian": False})
    names = [c[0] for c in api.calls]
    assert names[1:4] == ["motion_enable", "set_mode", "set_state"]
    assert arm.read_joints() == [0.0] * 7
    assert arm.move_joints([1, 2, 3, 4, 5, 6, 7], 30.0, 200.0) == 0
    kw = api.calls[-1][2]
    assert kw == dict(angle=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], speed=30.0, mvacc=200.0, is_radian=False, wait=False)
    arm.stop()
    assert api.calls[-1] == ("set_state", (), {"state": 4})
    arm.emergency_stop()
    assert api.calls[-1][0] == "emergency_stop"
    arm.close()
    assert api.calls[-1][0] == "disconnect"


def test_real_commands_still_go_through_the_safety_layer(fake_sdk, cfg):
    arm = make_arm(cfg, real=True, clock=lambda: 1.0)
    assert arm.is_real
    r = arm.command([90, 0, 0, 0, 0, 0, 0], now=1.0)
    sent = arm.backend._arm.calls[-1][2]
    assert r.sent and sent["angle"][0] == pytest.approx(cfg.safety.max_joint_speed_deg_s / cfg.safety.command_rate_hz)
    assert sent["speed"] == cfg.safety.max_joint_speed_deg_s

import numpy as np
import pytest

from gesturearm.arms import make_arm
from gesturearm.arms.sim import SimArm
from gesturearm.config import ConfigError, load_config, validate
from gesturearm.safety import SafeArm, SafetyError, limits_from_start


def test_targets_are_clamped_to_the_window(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    lo, hi = arm.limits.lo, arm.limits.hi
    for k in range(200):  # push hard past the limits for 20 s
        clock.t = k * 0.1
        arm.command([1000, -1000, 0, 0, 0, 1000, 0], now=clock.t)
    q = arm.last_command
    assert arm.limits.contains(q)
    assert q[0] == pytest.approx(hi[0]) and q[1] == pytest.approx(lo[1]) and q[5] == pytest.approx(hi[5])
    assert hi[0] == 60 and lo[1] == -25 and hi[5] == 90  # default window around a zero start


def test_joints_that_are_not_driven_are_locked(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    arm.command([0, 0, 50, 50, 50, 0, 50], now=1.0)
    assert np.allclose(arm.last_command[[2, 3, 4, 6]], 0)


def test_step_size_is_speed_limited(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    r = arm.command([50, 0, 0, 0, 0, 0, 0], now=1.0)
    max_step = cfg.safety.max_joint_speed_deg_s / cfg.safety.command_rate_hz
    assert r.sent and r.command[0] == pytest.approx(max_step)
    sim = arm.backend
    assert sim.commands[-1][2] == cfg.safety.max_joint_speed_deg_s  # speed passed to the arm
    assert sim.commands[-1][3] == cfg.safety.max_joint_acc_deg_s2


def test_rate_limit(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=1.00).sent
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=1.05).reason == "rate_limited"
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=1.10).sent
    sent_times = [c[0] for c in arm.backend.commands]
    assert len(sent_times) == 2


def test_deadband(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    assert arm.command([0.1, 0, 0, 0, 0, 0, 0], now=1.0).reason == "deadband"


def test_emergency_stop_latches(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    arm.emergency_stop("test")
    assert arm.backend.estopped
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=5.0).reason == "estop"
    assert arm.resume() is False
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=9.0).reason == "estop"


def test_stop_and_resume(cfg, clock):
    arm = make_arm(cfg, clock=clock)
    arm.stop("test")
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=1.0).reason == "stopped"
    assert arm.resume()
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=2.0).sent


class ExplodingSim(SimArm):
    def move_joints(self, *a, **k):
        raise ConnectionError("cable unplugged")


class ErrorSim(SimArm):
    @property
    def has_error(self):
        return True


class BusySim(SimArm):
    def queued_commands(self):
        return 10


@pytest.mark.parametrize("cls,reason", [(ExplodingSim, "estop"), (ErrorSim, "estop"), (BusySim, "queue_full")])
def test_backend_failures(cfg, clock, cls, reason):
    backend = cls([0] * 7, clock=clock)
    arm = SafeArm(backend, limits_from_start([0] * 7, cfg), cfg.safety, [0] * 7, clock=clock)
    assert arm.command([5, 0, 0, 0, 0, 0, 0], now=1.0).reason == reason
    if reason == "estop":
        assert arm.estopped and backend.estopped


def test_refuses_to_start_outside_absolute_limits(cfg):
    start = [0.0] * 7
    start[1] = -80.0  # J2 outside [-60, 60]
    with pytest.raises(SafetyError):
        limits_from_start(start, cfg)


def test_window_is_intersected_with_absolute_limits(cfg):
    start = [110.0, 0, 0, 0, 0, 0, 0]  # J1 near its absolute max of 120
    lim = limits_from_start(start, cfg)
    assert lim.hi[0] == 120 and lim.lo[0] == 50


@pytest.mark.parametrize("key,value", [
    ("max_joint_speed_deg_s", 300.0),
    ("max_joint_acc_deg_s2", 5000.0),
    ("command_rate_hz", 100.0),
    ("max_joint_speed_deg_s", 0.0),
])
def test_config_cannot_raise_hard_ceilings(key, value):
    c = load_config()
    setattr(c.safety, key, value)
    with pytest.raises(ConfigError):
        validate(c)


def test_unknown_config_keys_are_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("safety:\n  max_joint_sped_deg_s: 10\n")
    with pytest.raises(ConfigError):
        load_config(p)

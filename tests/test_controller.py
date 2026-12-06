import numpy as np
import pytest

from gesturearm.arms import make_arm
from gesturearm.controller import Controller, State, wrap_deg
from gesturearm.landmarks import Observation
from gesturearm.synthetic import make_hand


class Rig:
    """Controller + simulated arm driven at 30 fps on a fake clock."""

    def __init__(self, cfg, clock):
        self.clock = clock
        self.arm = make_arm(cfg, clock=clock)
        self.ctl = Controller(cfg, self.arm)
        self.t = 0.0

    def feed(self, hands, frames=1):
        st = None
        for _ in range(frames):
            self.t += 1 / 30
            self.clock.t = self.t
            st = self.ctl.step(Observation(self.t, list(hands)))
        return st


def open_at(x, y=0.5, roll=0.0):
    return make_hand((x, y), curl=0.0, roll_deg=roll)


def fist_at(x, y=0.5):
    return make_hand((x, y), curl=1.0)


def test_wrap_deg():
    assert wrap_deg(190) == pytest.approx(-170)
    assert wrap_deg(-190) == pytest.approx(170)


def test_open_palm_engages_and_moves_relative_to_engage_point(cfg, clock):
    rig = Rig(cfg, clock)
    st = rig.feed([open_at(0.3)], frames=6)
    assert st.state == State.ENGAGED
    assert np.allclose(rig.arm.last_command, 0)  # engaging alone does not move the arm
    # Move the hand 0.1 to the right over ~2 s: J1 target = -90 * 0.1 = -9 deg.
    for k in range(60):
        rig.feed([open_at(0.3 + 0.1 * (k + 1) / 60)])
    rig.feed([open_at(0.4)], frames=30)
    assert rig.arm.last_command[0] == pytest.approx(-9.0, abs=0.6)


def test_fist_releases_clutch_and_arm_does_not_follow(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    for k in range(30):
        rig.feed([open_at(0.5 + 0.1 * (k + 1) / 30)])
    rig.feed([open_at(0.6)], frames=20)
    held = rig.arm.last_command.copy()
    st = rig.feed([fist_at(0.6)], frames=6)
    assert st.state == State.DISENGAGED
    n_cmds = len(rig.arm.backend.commands)
    for k in range(30):  # move the fist all the way back
        rig.feed([fist_at(0.6 - 0.2 * (k + 1) / 30)])
    assert len(rig.arm.backend.commands) == n_cmds
    assert np.allclose(rig.arm.last_command, held)


def test_reengage_continues_from_where_the_arm_is(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    for k in range(30):
        rig.feed([open_at(0.5 + 0.1 * (k + 1) / 30)])
    rig.feed([open_at(0.6)], frames=20)
    rig.feed([fist_at(0.6)], frames=6)
    rig.feed([fist_at(0.4)], frames=10)
    held = rig.arm.last_command.copy()
    st = rig.feed([open_at(0.4)], frames=10)  # open again somewhere else
    assert st.state == State.ENGAGED
    assert np.allclose(rig.arm.last_command, held)  # no jump


def test_two_hands_stop_is_latched_until_resume(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    st = rig.feed([open_at(0.3), open_at(0.7)])
    assert st.state == State.STOPPED and "two_hands_stop" in st.events
    assert rig.arm.stopped and rig.arm.backend.stopped
    n_cmds = len(rig.arm.backend.commands)
    st = rig.feed([open_at(0.8)], frames=30)  # one hand again: still stopped
    assert st.state == State.STOPPED and len(rig.arm.backend.commands) == n_cmds
    assert rig.ctl.resume()
    st = rig.feed([open_at(0.8)])
    assert st.state == State.DISENGAGED  # must re-confirm the open palm first
    st = rig.feed([open_at(0.8)], frames=5)
    assert st.state == State.ENGAGED


def test_two_hands_stop_works_on_the_first_frame(cfg, clock):
    rig = Rig(cfg, clock)
    st = rig.feed([open_at(0.3), fist_at(0.7)])
    assert st.state == State.STOPPED


def test_hand_lost_disengages_after_timeout(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    st = rig.feed([], frames=5)  # ~0.17 s: still engaged
    assert st.state == State.ENGAGED
    st = rig.feed([], frames=15)  # > 0.5 s
    assert st.state == State.DISENGAGED and rig.ctl.gestures.stable.value == "none"


def test_no_commands_while_hand_shape_is_changing(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    n = len(rig.arm.backend.commands)
    # Fist frames that are not yet confirmed (debounce) while the hand moves:
    st = rig.feed([fist_at(0.7)], frames=2)
    assert st.state == State.ENGAGED and st.target is None
    assert len(rig.arm.backend.commands) == n


def test_emergency_stop_from_controller(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5)], frames=6)
    rig.ctl.emergency_stop()
    st = rig.feed([open_at(0.9)], frames=10)
    assert st.state == State.ESTOP and rig.arm.backend.estopped
    assert not rig.ctl.resume()


def test_roll_drives_roll_joint(cfg, clock):
    rig = Rig(cfg, clock)
    rig.feed([open_at(0.5, roll=0)], frames=6)
    for k in range(30):
        rig.feed([open_at(0.5, roll=20 * (k + 1) / 30)])
    rig.feed([open_at(0.5, roll=20)], frames=20)
    assert rig.arm.last_command[cfg.control.roll_joint - 1] == pytest.approx(20.0, abs=0.6)

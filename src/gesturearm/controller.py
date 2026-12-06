"""Turns hand observations into safe arm commands.

State machine::

    DISENGAGED --open palm (debounced)--> ENGAGED
    ENGAGED    --fist / hand lost-------> DISENGAGED
    any        --two hands visible------> STOPPED   (latched; resume() to leave)
    any        --e-stop / arm error-----> ESTOP     (latched; restart the program)

The clutch works like lifting a mouse off the desk: when control engages, the
current hand pose and the arm's current joints become the reference, and from
then on the arm moves by (hand - reference) * gain. Close the hand, move it
somewhere comfortable, open it again and the arm continues from where it
stopped instead of jumping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .config import Config
from .gestures import Gesture, GestureClassifier
from .landmarks import Hand, Observation
from .safety import CommandResult, SafeArm


class State(str, Enum):
    DISENGAGED = "disengaged"
    ENGAGED = "engaged"
    STOPPED = "stopped"
    ESTOP = "estop"


def wrap_deg(a: float) -> float:
    """Wrap an angle difference to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class Status:
    t: float
    state: State
    gesture: Gesture
    raw_gesture: Gesture
    n_hands: int
    target: list[float] | None = None
    result: CommandResult | None = None
    note: str = ""
    palm: list[float] | None = None
    roll: float | None = None
    events: list[str] = field(default_factory=list)


class Controller:
    def __init__(self, cfg: Config, arm: SafeArm):
        self.cfg = cfg
        self.arm = arm
        self.gestures = GestureClassifier(cfg.gestures)
        self.state = State.DISENGAGED
        self._last_hand_t: float | None = None
        self._ref_palm: np.ndarray | None = None
        self._ref_roll = 0.0
        self._ref_joints: np.ndarray | None = None

    # -- clutch -------------------------------------------------------------
    def _engage(self, hand: Hand) -> None:
        self._ref_palm = hand.palm_center()
        self._ref_roll = hand.roll_deg()
        self._ref_joints = self.arm.last_command.copy()
        self.state = State.ENGAGED

    def _disengage(self) -> None:
        self._ref_palm = None
        self._ref_joints = None
        if self.state == State.ENGAGED:
            self.state = State.DISENGAGED

    def target_for(self, hand: Hand) -> np.ndarray:
        """Joint target for ``hand`` relative to the clutch reference."""
        c = self.cfg.control
        d = hand.palm_center() - self._ref_palm
        target = self._ref_joints.copy()
        target[c.pan_joint - 1] += c.pan_sign * c.pan_gain_deg * d[0]
        target[c.lift_joint - 1] += c.lift_sign * c.lift_gain_deg * d[1]
        if c.roll_joint:
            target[c.roll_joint - 1] += c.roll_sign * c.roll_gain * wrap_deg(hand.roll_deg() - self._ref_roll)
        return target

    # -- external commands ----------------------------------------------------
    def manual_stop(self, reason: str = "manual stop") -> None:
        self.arm.stop(reason)
        self._disengage()
        self.state = State.STOPPED

    def resume(self) -> bool:
        """Leave STOPPED. Control stays disengaged until an open palm is shown again
        (an open palm that is already in view must be re-confirmed first)."""
        if self.state == State.ESTOP or not self.arm.resume():
            return False
        self.gestures.reset()
        self._disengage()
        self.state = State.DISENGAGED
        return True

    def emergency_stop(self, reason: str = "emergency stop key") -> None:
        self.arm.emergency_stop(reason)
        self._disengage()
        self.state = State.ESTOP

    # -- main step --------------------------------------------------------------
    def step(self, obs: Observation) -> Status:
        n = len(obs.hands)
        events: list[str] = []

        if self.arm.estopped:
            self._disengage()
            self.state = State.ESTOP
            return Status(obs.t, self.state, Gesture.NONE, Gesture.NONE, n, note=self.arm.stop_reason)

        if n >= 2:
            if self.state != State.STOPPED:
                events.append("two_hands_stop")
            self.arm.stop("two hands visible")
            self.gestures.reset()
            self._disengage()
            self.state = State.STOPPED
            return Status(obs.t, self.state, Gesture.NONE, Gesture.NONE, n,
                          note="two hands visible: stopped (press r to resume)", events=events)

        if self.state == State.STOPPED or self.arm.stopped:
            self.state = State.STOPPED
            # Keep classifying so the overlay (and the logs) still show the gesture,
            # but never command anything while stopped.
            g = self.gestures.update(obs.hands[0] if n else None)
            return Status(obs.t, self.state, g, self.gestures.raw if n else Gesture.NONE, n,
                          note=f"stopped: {self.arm.stop_reason} (press r to resume)")

        if n == 0:
            lost_for = obs.t - self._last_hand_t if self._last_hand_t is not None else float("inf")
            if lost_for > self.cfg.control.hand_lost_timeout_s:
                if self.state == State.ENGAGED:
                    events.append("hand_lost_disengage")
                self.gestures.update(None)
                self._disengage()
            return Status(obs.t, self.state, self.gestures.stable, Gesture.NONE, 0,
                          note="no hand", events=events)

        hand = obs.hands[0]
        self._last_hand_t = obs.t
        g = self.gestures.update(hand)
        raw = self.gestures.raw
        status = Status(obs.t, self.state, g, raw, n, palm=hand.palm_center().tolist(), roll=hand.roll_deg())

        if self.state == State.DISENGAGED and g == Gesture.OPEN:
            self._engage(hand)
            events.append("clutch_engaged")
        elif self.state == State.ENGAGED and g == Gesture.FIST:
            self._disengage()
            events.append("clutch_released")

        if self.state == State.ENGAGED:
            if raw == Gesture.OPEN:
                target = self.target_for(hand)
                status.target = target.tolist()
                status.result = self.arm.command(target, now=obs.t)
                if self.arm.estopped:
                    self.state = State.ESTOP
            else:
                # Hand is changing shape (e.g. closing into a fist): hold rather
                # than let the shape change drag the arm.
                status.note = "holding: hand shape changing"
        status.state = self.state
        status.events = events
        return status

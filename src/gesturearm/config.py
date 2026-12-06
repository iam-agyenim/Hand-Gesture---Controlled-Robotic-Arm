"""Load and validate the YAML config into plain dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ArmConfig:
    ip: str = "192.168.1.220"
    num_joints: int = 7
    sim_start_deg: list[float] = field(default_factory=lambda: [0.0] * 7)


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True


@dataclass
class TrackingConfig:
    max_num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5


@dataclass
class FilterConfig:
    enabled: bool = True
    min_cutoff: float = 1.0
    beta: float = 20.0
    d_cutoff: float = 1.0


@dataclass
class GestureConfig:
    extend_on: float = 1.55
    extend_off: float = 1.30
    confirm_frames: int = 4


@dataclass
class ControlConfig:
    pan_joint: int = 1
    lift_joint: int = 2
    roll_joint: int = 6
    pan_gain_deg: float = 90.0
    lift_gain_deg: float = 60.0
    roll_gain: float = 1.0
    pan_sign: int = -1
    lift_sign: int = 1
    roll_sign: int = 1
    hand_lost_timeout_s: float = 0.5


@dataclass
class SafetyConfig:
    range_from_start_deg: dict[str, float] = field(
        default_factory=lambda: {"pan": 60.0, "lift": 25.0, "roll": 90.0}
    )
    absolute_limits_deg: list[list[float]] = field(
        default_factory=lambda: [[-120, 120], [-60, 60], [-60, 60], [-60, 60],
                                 [-60, 60], [-120, 120], [-120, 120]]
    )
    max_joint_speed_deg_s: float = 30.0
    max_joint_acc_deg_s2: float = 200.0
    command_rate_hz: float = 10.0
    deadband_deg: float = 0.5
    max_queued_commands: int = 2


@dataclass
class Config:
    arm: ArmConfig = field(default_factory=ArmConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)


# Hard ceilings that a config file cannot raise. They exist so a typo such as
# "max_joint_speed_deg_s: 300" fails loudly instead of reaching the arm.
MAX_ALLOWED_SPEED_DEG_S = 60.0
MAX_ALLOWED_ACC_DEG_S2 = 500.0
MAX_ALLOWED_RATE_HZ = 30.0


class ConfigError(ValueError):
    pass


def _build(cls, data: dict[str, Any] | None):
    data = data or {}
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{cls.__name__}': {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        f = known[name]
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        if is_dataclass(default):
            kwargs[name] = _build(type(default), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def validate(cfg: Config) -> Config:
    n = cfg.arm.num_joints
    if n not in (5, 6, 7):
        raise ConfigError("arm.num_joints must be 5, 6 or 7")
    if len(cfg.arm.sim_start_deg) < n:
        raise ConfigError("arm.sim_start_deg needs one value per joint")
    if len(cfg.safety.absolute_limits_deg) < n:
        raise ConfigError("safety.absolute_limits_deg needs one [min, max] per joint")
    for i, (lo, hi) in enumerate(cfg.safety.absolute_limits_deg[:n], start=1):
        if not lo < hi:
            raise ConfigError(f"safety.absolute_limits_deg J{i}: min must be < max")
    c = cfg.control
    for name in ("pan_joint", "lift_joint"):
        j = getattr(c, name)
        if not 1 <= j <= n:
            raise ConfigError(f"control.{name} must be between 1 and {n}")
    if not 0 <= c.roll_joint <= n:
        raise ConfigError(f"control.roll_joint must be 0 (off) or between 1 and {n}")
    driven = [j for j in (c.pan_joint, c.lift_joint, c.roll_joint) if j]
    if len(set(driven)) != len(driven):
        raise ConfigError("control: pan/lift/roll joints must be different")
    for name in ("pan_sign", "lift_sign", "roll_sign"):
        if getattr(c, name) not in (-1, 1):
            raise ConfigError(f"control.{name} must be 1 or -1")
    s = cfg.safety
    if not 0 < s.max_joint_speed_deg_s <= MAX_ALLOWED_SPEED_DEG_S:
        raise ConfigError(f"safety.max_joint_speed_deg_s must be in (0, {MAX_ALLOWED_SPEED_DEG_S}]")
    if not 0 < s.max_joint_acc_deg_s2 <= MAX_ALLOWED_ACC_DEG_S2:
        raise ConfigError(f"safety.max_joint_acc_deg_s2 must be in (0, {MAX_ALLOWED_ACC_DEG_S2}]")
    if not 0 < s.command_rate_hz <= MAX_ALLOWED_RATE_HZ:
        raise ConfigError(f"safety.command_rate_hz must be in (0, {MAX_ALLOWED_RATE_HZ}]")
    for k in ("pan", "lift", "roll"):
        if s.range_from_start_deg.get(k, 0) < 0:
            raise ConfigError(f"safety.range_from_start_deg.{k} must be >= 0")
    g = cfg.gestures
    if not g.extend_off < g.extend_on:
        raise ConfigError("gestures.extend_off must be smaller than gestures.extend_on (hysteresis)")
    if g.confirm_frames < 1:
        raise ConfigError("gestures.confirm_frames must be >= 1")
    if cfg.tracking.max_num_hands < 2:
        raise ConfigError("tracking.max_num_hands must be >= 2 for the two-hands stop rule")
    return cfg


def default_config_path() -> Path:
    return Path(str(resources.files("gesturearm") / "default.yaml"))


def load_config(path: str | Path | None = None) -> Config:
    """Load ``path`` (or the packaged default.yaml) and validate it."""
    p = Path(path) if path else default_config_path()
    with open(p, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    return validate(_build(Config, data))

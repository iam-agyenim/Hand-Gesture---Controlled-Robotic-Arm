"""Command-line entry point: ``gesturearm`` (or ``python -m gesturearm``).

Simulation is the default. ``--real`` is the only way to talk to the hardware.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import __version__
from .arms import make_arm
from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gesturearm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: the packaged default.yaml)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true",
                     help="feed the scripted synthetic hand instead of a camera (no camera needed)")
    src.add_argument("--replay", metavar="LOG", help="replay landmarks from a session log (.jsonl)")
    p.add_argument("--real", action="store_true",
                   help="drive the REAL xArm (camera input only). Without it everything is simulated.")
    p.add_argument("--headless", action="store_true", help="no windows (for CI / machines without a display)")
    p.add_argument("--log", metavar="PATH", help="write a per-frame session log (.jsonl)")
    p.add_argument("--label", help="ground-truth gesture for every frame of this recording (open/fist/none), for eval")
    p.add_argument("--snapshot", metavar="PNG", help="save the sim view at the end of the run")
    p.add_argument("--no-filter", action="store_true", help="disable the One Euro filter")
    p.add_argument("--max-frames", type=int, help="stop after this many frames")
    p.add_argument("--camera", type=int, help="camera index (overrides config)")
    p.add_argument("--version", action="version", version=f"gesturearm {__version__}")
    return p


def _confirm_real(cfg) -> bool:
    s = cfg.safety
    print("\n=== REAL ARM MODE ===")
    print(f"xArm at {cfg.arm.ip}, {cfg.arm.num_joints} joints")
    print(f"max joint speed {s.max_joint_speed_deg_s} deg/s, acc {s.max_joint_acc_deg_s2} deg/s^2, "
          f"{s.command_rate_hz} commands/s")
    print(f"window around start pose: {s.range_from_start_deg} deg")
    print("Keep a hand on the hardware emergency stop. Two hands in view = stop, space = stop, e = E-STOP.")
    try:
        return input("Type 'move' to continue: ").strip() == "move"
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.no_filter:
        cfg.filter.enabled = False
    if args.camera is not None:
        cfg.camera.index = args.camera

    if args.real and (args.synthetic or args.replay):
        print("--real only works with live camera input, never with --synthetic or --replay.", file=sys.stderr)
        return 2
    if args.real and not _confirm_real(cfg):
        print("Not confirmed; nothing was sent to the arm.")
        return 1

    from .app import ReplayClock, frames_from_pairs, run

    show = not args.headless
    meta = {"version": __version__, "mode": "real" if args.real else "simulation",
            "source": "synthetic" if args.synthetic else ("replay" if args.replay else "camera"),
            "filter": vars(cfg.filter), "gestures": vars(cfg.gestures), "safety": vars(cfg.safety),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if args.synthetic or args.replay:
        from .synthetic import scenario
        from .telemetry import replay

        clock = ReplayClock()
        arm = make_arm(cfg, real=False, clock=clock)
        pairs = scenario() if args.synthetic else replay(args.replay)
        source_close = None
        frames = frames_from_pairs(pairs)
    else:
        from .app import Frame
        from .tracker import CameraHandSource

        clock = None
        arm = make_arm(cfg, real=args.real)
        try:
            cam = CameraHandSource(cfg.camera, cfg.tracking)
        except BaseException:
            arm.close()
            raise
        source_close = cam.close
        frames = (Frame(o, img, tm) for o, img, tm in cam)

    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    try:
        summary = run(cfg, frames, arm, show=show, log_path=args.log, snapshot_path=args.snapshot,
                      replay_clock=clock, realtime=show, max_frames=args.max_frames,
                      label=args.label, meta=meta)
    finally:
        arm.close()
        if source_close:
            source_close()
    print(f"frames={summary.frames} commands_sent={summary.commands_sent} final_state={summary.final_state}")
    print("events:", ", ".join(f"{t:.2f}s {e}" for t, e in summary.events) or "none")
    print("final command (deg):", [round(x, 1) for x in summary.final_command])
    return 0


if __name__ == "__main__":
    sys.exit(main())

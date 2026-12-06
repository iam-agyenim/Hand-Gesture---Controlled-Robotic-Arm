"""How closely the arm follows its commands, from a session log.

    python eval/arm_tracking.py runs/real_sweep.jsonl

Compares the commanded angle with the measured angle (get_servo_angle on the
real arm, the simple speed-limited model in simulation) for the pan joint.
"""

import argparse
import json
import sys

from gesturearm.metrics import arm_tracking, source_label
from gesturearm.telemetry import read_log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--joint", type=int, default=1, help="1-based joint (default 1, the pan joint)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    meta, recs = read_log(a.log)
    res = arm_tracking(recs, a.joint)
    res["source"] = source_label(meta)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"[{res['source']}] {a.log}  J{a.joint}, {res['n']} frames")
    if res["n"]:
        print(f"lag {res['lag_ms']:.0f} ms   rms error {res['rms_error_deg']:.2f} deg   "
              f"max error {res['max_abs_error_deg']:.2f} deg   commanded range {res['range_deg']:.1f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())

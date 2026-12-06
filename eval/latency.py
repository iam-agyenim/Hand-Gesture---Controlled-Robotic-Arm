"""Pipeline latency and frame rate from a session log.

    python eval/latency.py runs/live.jsonl

Only meaningful for camera sessions (in --synthetic/--replay runs the
timestamps are the data's own, so latency is 0 by construction).
"""

import argparse
import json
import sys

from gesturearm.metrics import latency_ms, source_label
from gesturearm.telemetry import read_log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = ap.parse_args(argv)
    meta, recs = read_log(a.log)
    res = latency_ms(recs)
    res["source"] = source_label(meta)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    p, k = res["pipeline"], res["tracking"]
    print(f"[{res['source']}] {a.log}")
    print(f"frames: {p['n']}   fps: {res['fps']:.1f}")
    print(f"pipeline latency ms  p50 {p['p50']:.1f}  p95 {p['p95']:.1f}  max {p['max']:.1f}")
    print(f"  of which tracking  p50 {k['p50']:.1f}  p95 {k['p95']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

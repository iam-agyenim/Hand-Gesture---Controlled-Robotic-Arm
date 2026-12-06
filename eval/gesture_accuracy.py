"""Gesture accuracy and flicker from one or more labelled session logs.

    python eval/gesture_accuracy.py runs/open.jsonl runs/fist.jsonl

Each log must have been recorded with --label open or --label fist. Reports
the debounced gesture (what the controller acts on) and, for comparison, the
raw per-frame gesture.
"""

import argparse
import json
import sys

from gesturearm.metrics import gesture_accuracy, source_label
from gesturearm.telemetry import read_log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    recs, sources = [], set()
    for path in a.logs:
        meta, r = read_log(path)
        recs += r
        sources.add(source_label(meta))
    res = {
        "source": "; ".join(sorted(sources)),
        "debounced": gesture_accuracy(recs, "gesture"),
        "raw": gesture_accuracy(recs, "raw_gesture"),
    }
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"[{res['source']}]")
    for k in ("debounced", "raw"):
        m = res[k]
        print(f"{k:9s} accuracy {100 * m['accuracy']:.1f}%  on {m['frames_with_hand']} frames with a hand "
              f"(detection {100 * m['detection_rate']:.1f}%), flicker {m['flicker_per_min']:.1f}/min")
        print(f"          confusion {m['confusion']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

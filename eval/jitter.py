"""Jitter of the palm position, raw vs One Euro filtered, from a session log.

    python eval/jitter.py runs/still.jsonl
    python eval/jitter.py runs/still.jsonl --min-cutoff 0.5 --beta 20   # try other settings

Record the log while holding one open hand still (see RUN_EVAL.md). The raw
landmarks in the log are re-filtered here, so different filter settings can be
compared on the same recording. Also reports the filter lag on any motion in
the clip (use a clip with motion, e.g. runs/sweep.jsonl, for that number).
"""

import argparse
import json
import sys

from gesturearm.config import load_config
from gesturearm.metrics import jitter_px, palm_series, refilter, source_label, xcorr_lag_ms
from gesturearm.telemetry import read_log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--config", help="config whose filter and camera settings to use")
    ap.add_argument("--min-cutoff", type=float)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--d-cutoff", type=float)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    mc = a.min_cutoff if a.min_cutoff is not None else cfg.filter.min_cutoff
    beta = a.beta if a.beta is not None else cfg.filter.beta
    dc = a.d_cutoff if a.d_cutoff is not None else cfg.filter.d_cutoff
    meta, recs = read_log(a.log)
    t, xy = palm_series(recs)
    if len(t) < 10:
        print("not enough single-hand frames in this log", file=sys.stderr)
        return 1
    filt = refilter(t, xy, mc, beta, dc)
    w, h = cfg.camera.width, cfg.camera.height
    raw_j, filt_j = jitter_px(xy, w, h), jitter_px(filt, w, h)
    res = {
        "source": source_label(meta),
        "frames": int(len(t)),
        "filter": {"min_cutoff": mc, "beta": beta, "d_cutoff": dc},
        "jitter_px_raw": raw_j,
        "jitter_px_filtered": filt_j,
        "reduction_pct": 100.0 * (1 - filt_j / raw_j) if raw_j > 0 else float("nan"),
        "lag_ms": xcorr_lag_ms(t, xy[:, 0], filt[:, 0]),
    }
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"[{res['source']}] {a.log}  ({res['frames']} frames, {w}x{h} px)")
    print(f"filter: min_cutoff={mc} beta={beta} d_cutoff={dc}")
    print(f"jitter raw {raw_j:.2f} px -> filtered {filt_j:.2f} px  ({res['reduction_pct']:.0f}% lower)")
    print(f"filter lag (x, cross-correlation): {res['lag_ms']:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())

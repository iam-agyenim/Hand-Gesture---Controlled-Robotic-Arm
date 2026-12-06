"""Metrics used by the eval/ scripts. Pure functions over session-log records.

Definitions (also in RUN_EVAL.md):

* **pipeline latency**: ``t_done - t_capture`` per frame: from the moment the
  camera frame was returned by OpenCV to the moment the controller finished
  (command handed to the SDK). Excludes camera exposure/USB delay and the
  arm's own motion.
* **jitter**: standard deviation of the palm-centre position about its mean,
  for a clip in which the hand is held still. Reported in pixels using the
  camera resolution stored in the config (normalised units * width/height).
* **filter lag**: shift (ms) that maximises the cross-correlation between the
  raw and the filtered palm x-trajectory of a clip with motion.
* **gesture accuracy**: share of frames whose debounced gesture equals the
  recording's label (frames with no hand detected are counted separately).
* **flicker rate**: debounced gesture changes per minute while the label is constant.
* **arm tracking lag**: shift (ms) maximising the cross-correlation between
  the commanded and the measured angle of the pan joint.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .filters import OneEuroFilter


def percentiles(x, ps=(50, 95, 99)) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {f"p{p}": float("nan") for p in ps} | {"mean": float("nan"), "max": float("nan"), "n": 0}
    out = {f"p{p}": float(np.percentile(x, p)) for p in ps}
    out.update(mean=float(x.mean()), max=float(x.max()), n=int(x.size))
    return out


def latency_ms(records: list[dict]) -> dict:
    total = [1000 * (r["t_done"] - r["t_capture"]) for r in records if "t_done" in r and "t_capture" in r]
    track = [1000 * (r["t_tracked"] - r["t_capture"]) for r in records if "t_tracked" in r and "t_capture" in r]
    ts = np.array([r["t"] for r in records], dtype=float)
    fps = float((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 and ts[-1] > ts[0] else float("nan")
    return {"pipeline": percentiles(total), "tracking": percentiles(track), "fps": fps}


def palm_series(records: list[dict]):
    """(t, raw palm xy) for frames with exactly one hand."""
    t, xy = [], []
    for r in records:
        if r.get("palm_raw") is not None and r.get("n_hands") == 1:
            t.append(r["t"])
            xy.append(r["palm_raw"])
    return np.asarray(t, dtype=float), np.asarray(xy, dtype=float).reshape(-1, 2)


def refilter(t, xy, min_cutoff, beta, d_cutoff) -> np.ndarray:
    f = OneEuroFilter(min_cutoff, beta, d_cutoff)
    return np.array([f(p, ti) for ti, p in zip(t, xy)])


def jitter_px(xy, width: int, height: int) -> float:
    """Std of position about its mean, combined over x and y, in pixels."""
    if len(xy) < 2:
        return float("nan")
    px = np.asarray(xy) * np.array([width, height])
    return float(np.sqrt(np.sum(np.var(px, axis=0))))


def xcorr_lag_ms(t, a, b, max_lag_s: float = 0.5) -> float:
    """Lag of ``b`` behind ``a`` (ms), by cross-correlation on a uniform resample."""
    t = np.asarray(t, dtype=float)
    if len(t) < 10 or t[-1] <= t[0]:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], dt)
    a = np.interp(grid, t, a) - np.mean(a)
    b = np.interp(grid, t, b) - np.mean(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    max_k = max(1, int(max_lag_s / dt))
    best_k, best = 0, -np.inf
    for k in range(0, max_k + 1):
        c = np.dot(a[: len(a) - k], b[k:]) / (len(a) - k)
        if c > best:
            best, best_k = c, k
    return 1000.0 * best_k * dt


def gesture_accuracy(records: list[dict], key: str = "gesture") -> dict:
    labelled = [r for r in records if r.get("label") in ("open", "fist")]
    with_hand = [r for r in labelled if r.get("n_hands", 0) >= 1]
    correct = sum(1 for r in with_hand if r[key] == r["label"])
    confusion = Counter((r["label"], r[key]) for r in with_hand)
    # Flicker: changes of the reported gesture while the label stays the same.
    changes, minutes = 0, 0.0
    prev = None
    for r in labelled:
        if prev is not None and prev["label"] == r["label"]:
            minutes += (r["t"] - prev["t"]) / 60.0
            if r[key] != prev[key]:
                changes += 1
        prev = r
    return {
        "frames_labelled": len(labelled),
        "frames_with_hand": len(with_hand),
        "accuracy": correct / len(with_hand) if with_hand else float("nan"),
        "detection_rate": len(with_hand) / len(labelled) if labelled else float("nan"),
        "flicker_per_min": changes / minutes if minutes > 0 else float("nan"),
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
    }


def arm_tracking(records: list[dict], joint: int) -> dict:
    rows = [r for r in records if r.get("measured") is not None]
    if not rows:
        return {"n": 0, "lag_ms": float("nan"), "rms_error_deg": float("nan")}
    t = np.array([r["t"] for r in rows], dtype=float)
    cmd = np.array([r["command"][joint - 1] for r in rows], dtype=float)
    meas = np.array([r["measured"][joint - 1] for r in rows], dtype=float)
    return {
        "n": len(rows),
        "lag_ms": xcorr_lag_ms(t, cmd, meas, max_lag_s=2.0),
        "rms_error_deg": float(np.sqrt(np.mean((cmd - meas) ** 2))),
        "max_abs_error_deg": float(np.max(np.abs(cmd - meas))),
        "range_deg": float(cmd.max() - cmd.min()),
    }


def source_label(meta: dict) -> str:
    """'real xArm' / 'simulation', plus a loud tag for synthetic input."""
    mode = "real xArm" if meta.get("mode") == "real" else "simulation"
    src = meta.get("source", "?")
    if src == "synthetic":
        return f"{mode}, SYNTHETIC input - do not report"
    return f"{mode}, {src} input"

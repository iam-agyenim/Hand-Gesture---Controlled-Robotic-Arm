"""Per-frame session log (JSON Lines) and replay of such logs.

Each line is one camera frame. The raw landmarks are stored, so a session
recorded with a real camera can be replayed later through a different filter
or gesture setting, and the eval scripts can compute jitter, latency and
gesture accuracy from it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .controller import Status
from .landmarks import Hand, Observation


class SessionLog:
    def __init__(self, path: str | Path, meta: dict):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self._fh.write(json.dumps({"meta": meta}) + "\n")

    def write(self, raw: Observation, filtered: Observation, st: Status, timings: dict,
              command, measured, label: str | None = None) -> None:
        rec = {
            "t": raw.t,
            **{k: round(v, 6) for k, v in timings.items()},
            "label": label,
            "state": st.state.value,
            "gesture": st.gesture.value,
            "raw_gesture": st.raw_gesture.value,
            "n_hands": st.n_hands,
            "events": st.events,
            "palm_raw": raw.hands[0].palm_center().round(6).tolist() if raw.hands else None,
            "palm_filt": filtered.hands[0].palm_center().round(6).tolist() if filtered.hands else None,
            "target": [round(x, 4) for x in st.target] if st.target else None,
            "sent": bool(st.result and st.result.sent),
            "reason": st.result.reason if st.result else st.note,
            "command": [round(float(x), 4) for x in command],
            "measured": [round(float(x), 4) for x in measured] if measured is not None else None,
            "hands_raw": [
                {"handedness": h.handedness, "score": round(h.score, 4), "points": h.points.round(6).tolist()}
                for h in raw.hands
            ],
        }
        self._fh.write(json.dumps(rec) + "\n")

    def close(self) -> None:
        self._fh.close()


def read_log(path: str | Path) -> tuple[dict, list[dict]]:
    """Return (meta, records)."""
    meta, recs = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "meta" in obj and len(obj) == 1:
                meta = obj["meta"]
            else:
                recs.append(obj)
    return meta, recs


def replay(path: str | Path) -> Iterator[tuple[Observation, str | None]]:
    """Yield (raw observation, label) from a session log."""
    _, recs = read_log(path)
    for r in recs:
        hands = [Hand(h["points"], h.get("handedness", "Unknown"), h.get("score", 1.0)) for h in r["hands_raw"]]
        yield Observation(r["t"], hands), r.get("label")

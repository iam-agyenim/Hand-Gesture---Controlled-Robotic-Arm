# Architecture

## Data flow

```mermaid
flowchart LR
    CAM[Webcam<br/>OpenCV] --> MP[MediaPipe Hands<br/>21 landmarks / hand]
    SYN[Synthetic script<br/>or session-log replay] --> OBS
    MP --> OBS[Observation<br/>t, hands]
    OBS --> F[One Euro filter<br/>per hand]
    F --> G[Gesture classifier<br/>hysteresis + debounce]
    F --> C
    G --> C[Controller<br/>clutch, two-hands stop,<br/>hand-lost timeout]
    C -->|joint target| S[SafeArm<br/>limits, speed, rate,<br/>deadband, e-stop]
    S -->|default| SIM[SimArm]
    S -->|--real only| REAL[XArmReal<br/>xArm Python SDK]
    C --> UI[Overlay + sim view]
    C --> LOG[(Session log<br/>.jsonl)]
    LOG --> EVAL[eval/*.py]
```

`SafeArm` is the only object that can send a motion command; `make_arm()` always
returns one, whichever backend is underneath.

## Controller states

```mermaid
stateDiagram-v2
    [*] --> Disengaged
    Disengaged --> Engaged: open palm (debounced)
    Engaged --> Disengaged: fist / hand lost > timeout
    Disengaged --> Stopped: two hands / space
    Engaged --> Stopped: two hands / space
    Stopped --> Disengaged: r (resume)
    Disengaged --> EStop: e / arm error / backend exception
    Engaged --> EStop: e / arm error / backend exception
    Stopped --> EStop: e
    EStop --> [*]: restart program
```

## Modules

| Module | Role |
|---|---|
| `landmarks.py` | `Hand` / `Observation` types, MediaPipe landmark indices |
| `filters.py` | One Euro filter and per-hand landmark smoother |
| `gestures.py` | Finger ratios, hysteresis, debounced OPEN / FIST / UNKNOWN |
| `controller.py` | State machine, clutch, hand-to-joint mapping |
| `safety.py` | `SafeArm`, joint window, all limits and stop latches |
| `arms/sim.py`, `arms/xarm_real.py` | Same interface; the real one wraps the SDK |
| `tracker.py`, `overlay.py`, `simview.py` | Camera + MediaPipe, OpenCV overlay, numpy sim view |
| `telemetry.py`, `metrics.py` | Session logs, replay, eval metrics |
| `synthetic.py` | Generated hands for tests and the headless demo |

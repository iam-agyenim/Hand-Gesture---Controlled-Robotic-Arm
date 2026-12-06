[![Demo: controlling a UFACTORY xArm with hand gestures](docs/demo-preview.gif)](docs/demo.mp4)

*Demo of the original 2024 version on the real xArm (open-hand wrist tracking).*

# Hand-Gesture-Controlled Robotic Arm

Move a UFACTORY xArm by moving your hand in front of a webcam. MediaPipe finds
21 landmarks on the hand; the position of the palm turns the base and lifts the
shoulder, and rotating the palm turns the wrist.

**Outcome.** The 2024 version (in [`legacy/`](legacy/), team project with Pavly
Hamin and Dhyey) drove the real arm with open-hand wrist tracking, as in the
video above. v2 (this branch) rebuilds it around safety: it runs in simulation
by default, every command passes through joint, speed and rate limits with
stop and emergency-stop latches, and the controls gain a clutch and a
two-hands stop. v2 is covered by 56 automated tests and runs end to end in
simulation; **it has not yet been run on the real arm**, so the real-arm
column below is still empty.

## Results

| Metric | Simulation (camera + sim arm) | Real xArm | Script |
|---|---|---|---|
| Pipeline latency p50 / p95 (ms) | … | … | `eval/latency.py` |
| Frame rate (fps) | … | … | `eval/latency.py` |
| Palm jitter, raw → filtered (px, hand still) | … | n/a | `eval/jitter.py` |
| One Euro filter lag (ms) | … | n/a | `eval/jitter.py` |
| Gesture accuracy, open / fist (debounced) | … | n/a | `eval/gesture_accuracy.py` |
| Gesture flicker (changes / min) | … | n/a | `eval/gesture_accuracy.py` |
| Arm tracking lag (ms) / RMS error (°), J1 | … | … | `eval/arm_tracking.py` |
| Stop checks: fist, two hands, space, `e`, hand out of view | n/a | … | manual, see RUN_EVAL.md |

Every number in this table must come from a log in this repo and the script in
its row; [RUN_EVAL.md](RUN_EVAL.md) has the exact commands. Numbers from the
synthetic test data are never reported here.

## What changed from 2024

Reading the 2024 code against the xArm SDK source turned up ten problems,
listed in [docs/legacy-bugs.md](docs/legacy-bugs.md) (found by reading the code, not by re-running it on the arm). The two biggest: angles
were converted to radians but sent to an SDK in degree mode, and the coordinate
mapping saturated, so each joint jumped between two angles instead of
following the hand. A closed fist also sent J1 to ±180° and every other joint to 0°.

| | 2024 (`legacy/`) | v2 |
|---|---|---|
| Default target | real arm, on import | simulation; real arm only with `--real` + typed confirmation |
| Limits | none | joint window around the start pose, speed and acceleration caps, rate limit, deadband |
| Stopping | close the window | two hands = stop, space = stop, `e` = emergency stop, controller errors latch an e-stop |
| Control | absolute wrist position | relative motion with a clutch (open palm engages, fist releases) |
| Smoothing | none | One Euro filter (Casiez, Roussel & Vogel, CHI 2012) |
| Gestures | `tip.y > pip.y`, upright hand only | rotation/scale-invariant ratios, hysteresis, debounce |
| Tests | none | 56 pytest tests + GitHub Actions |

## Run it

Python 3.10+.

```bash
git clone https://github.com/iam-agyenim/Hand-Gesture---Controlled-Robotic-Arm.git
cd Hand-Gesture---Controlled-Robotic-Arm
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

**Simulation without a camera** (scripted synthetic hand):

```bash
gesturearm --synthetic
```

**Simulation with your webcam** (needs OpenCV + MediaPipe):

```bash
pip install -e ".[vision]"
gesturearm
```

**Tests:**

```bash
pytest -q
```

**Real arm** (read the checklist in [RUN_EVAL.md](RUN_EVAL.md) first; keep the
hardware emergency stop in reach):

```bash
pip install -e ".[vision,real]"
gesturearm --real --config my-real.yaml
```

Other options: `--headless`, `--log runs/x.jsonl`, `--replay runs/x.jsonl`,
`--no-filter`, `--snapshot view.png`; see `gesturearm --help`.

### Controls

| Input | Effect |
|---|---|
| Open palm (held ~4 frames) | engage: the arm follows hand motion relative to this point |
| Fist | release: the arm holds; move your hand, open it again to continue |
| Two hands in view | stop (latched) |
| `space` / `r` | stop / resume |
| `e` | emergency stop (restart the program to move again) |
| `q` / `Esc` | quit (the arm is stopped first) |

Hand left/right turns J1 (base), up/down moves J2 (shoulder), palm rotation
turns J6, like `legacy/rotation.py`. Joints, gains, directions and every limit
live in [`src/gesturearm/default.yaml`](src/gesturearm/default.yaml).

## How it works

See [docs/architecture.md](docs/architecture.md) for the diagram. In short:
camera → MediaPipe → One Euro filter → gesture classifier → controller (clutch,
stops) → `SafeArm` → `SimArm` or the xArm SDK. `SafeArm` is the only path to a
motion command. All SDK calls (`set_servo_angle`, `set_mode`, `set_state`,
`emergency_stop`, `get_servo_angle`, `get_cmdnum`) and their units were checked
against the official [xArm-Python-SDK](https://github.com/xArm-Developer/xArm-Python-SDK)
source; the file and line for each is in
[`arms/xarm_real.py`](src/gesturearm/arms/xarm_real.py).

[LEARNING.md](LEARNING.md) explains the ideas behind each part.

## Limitations

- v2 has only been run in simulation and on synthetic data so far.
- The simulator is a speed-limited joint model with no dynamics, kinematics or
  collision checking; limits are in joint space, not around obstacles.
- The direction of each joint (`control.*_sign`) has to be checked in the sim
  view and then at low speed on the real arm.
- The One Euro filter defaults were chosen on synthetic noise and should be
  re-tuned on real recordings (RUN_EVAL.md shows how).
- Uses MediaPipe's `solutions.hands` API (mediapipe 0.10.x).

## Project layout

```
legacy/               original 2024 scripts, unchanged
src/gesturearm/       v2 package (config, filters, gestures, controller, safety, arms/)
tests/                pytest suite (no camera, MediaPipe or arm needed)
eval/                 latency, jitter, gesture accuracy, arm tracking scripts
docs/                 architecture diagram, legacy bug list, demo media
RUN_EVAL.md           how to produce the numbers in the results table
LEARNING.md           what each milestone teaches
```

## Credits

Original 2024 version by Richmond Agyenim-Boateng, Pavly Hamin and Dhyey.
v2 by Richmond Agyenim-Boateng. MIT licence, see [LICENSE](LICENSE).

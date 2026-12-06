[![Demo: controlling a UFACTORY xArm with hand gestures](docs/demo-preview.gif)](docs/demo.mp4)



# Hand-Gesture-Controlled Robotic Arm

Move a UFACTORY xArm by moving your hand in front of a webcam. Of the 21 hand
landmarks MediaPipe returns, the code uses five (the wrist and the four
knuckles) to get a palm centre, the index-to-pinky knuckle line to get the
palm's rotation, and fingertip-to-wrist distances to tell an open palm from a
fist. Moving the palm turns the base and lifts the shoulder; rotating it turns
the wrist.

▶ **[Watch the demo video](docs/demo.mp4)**

## Features

- **Simulation first.** Runs against a simulated arm by default; the real
  xArm is only used with `--real` and a typed confirmation.
- **Safety layer.** Every command passes through joint limits, speed and
  acceleration caps, a rate limit and a deadband, with stop and
  emergency-stop latches.
- **Clutch control.** An open palm engages, a fist releases; the arm follows
  your hand's motion, so it never jumps to where your hand is.
- **Two hands = stop**, plus keyboard stop, resume and emergency stop.
- **Smooth tracking.** One Euro filter (Casiez, Roussel & Vogel, CHI 2012) on
  the landmarks and gesture recognition with hysteresis.
- **On-screen overlay** showing the control state, the gesture and the joint limits.
- **Tested.** 56 automated tests run on every push (GitHub Actions).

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
turns J6. Joints, gains, directions and every limit
live in [`src/gesturearm/default.yaml`](src/gesturearm/default.yaml).

## How it works

See [docs/architecture.md](docs/architecture.md) for the diagram. In short:
camera → MediaPipe → One Euro filter → gesture classifier → controller (clutch,
stops) → `SafeArm` → `SimArm` or the xArm SDK. Inside the v2 package
(`src/gesturearm/`), `SafeArm` is the only path to a motion command. The
standalone `farming.py` script at the repo root is not part of v2: it talks to
the arm directly through `XArmAPI` and skips the safety layer. All SDK calls (`set_servo_angle`, `set_mode`, `set_state`,
`emergency_stop`, `get_servo_angle`, `get_cmdnum`) and their units were checked
against the official [xArm-Python-SDK](https://github.com/xArm-Developer/xArm-Python-SDK)
source; the file and line for each is in
[`arms/xarm_real.py`](src/gesturearm/arms/xarm_real.py).

[LEARNING.md](LEARNING.md) explains the ideas behind each part.

## Limitations

- v2 has only been run in simulation so far; measured results will be added
  after running [RUN_EVAL.md](RUN_EVAL.md) with a camera and the real arm.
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
farming.py            standalone pick-and-place script (connects to a real arm, no safety layer)
RUN_EVAL.md           how to measure latency, jitter, gesture accuracy and tracking
LEARNING.md           what each milestone teaches
```

## Credits

Original 2024 version by Richmond Agyenim-Boateng, Pavly Hamin and Dhyey.
v2 by Richmond Agyenim-Boateng. MIT licence, see [LICENSE](LICENSE).

Built with help from AI coding assistants.

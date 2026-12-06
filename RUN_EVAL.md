# Producing the real numbers

The README results table is empty (`…`) on purpose. Every number in it must
come from a log recorded with the steps below and the eval script named in
that row, and must be labelled **simulation** (camera + simulated arm) or
**real xArm**. The eval scripts print this label themselves; output from
`--synthetic` runs is tagged `SYNTHETIC input - do not report` and must never
go into the README.

## 0. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,vision]"          # camera + MediaPipe
pip install -e ".[real]"                # only on the machine connected to the arm
pytest -q
mkdir -p runs results
```

## 1. Camera + simulated arm (label: simulation)

Each command opens the camera and the sim view. Keep your hand 40-70 cm from
the camera, in normal room light. Press `q` to finish a recording early.

**Still hand (jitter).** Hold one open hand as still as you can for 10 s:

```bash
gesturearm --log runs/sim_still.jsonl --label open --max-frames 300
```

**Sweep (latency, filter lag).** Open palm to engage, then move your hand slowly
left-right and up-down for 20 s:

```bash
gesturearm --log runs/sim_sweep.jsonl --max-frames 600
```

**Gesture accuracy.** 20 s each; vary hand angle and distance, keep the gesture:

```bash
gesturearm --log runs/sim_open.jsonl --label open --max-frames 600
```

```bash
gesturearm --log runs/sim_fist.jsonl --label fist --max-frames 600
```

Then compute:

```bash
python eval/latency.py runs/sim_sweep.jsonl | tee results/sim_latency.txt
```

```bash
python eval/jitter.py runs/sim_still.jsonl | tee results/sim_jitter.txt
```

```bash
python eval/jitter.py runs/sim_sweep.jsonl | tee results/sim_filter_lag.txt
```

```bash
python eval/gesture_accuracy.py runs/sim_open.jsonl runs/sim_fist.jsonl | tee results/sim_gestures.txt
```

Optional: the defaults for the One Euro filter were chosen on synthetic noise.
Try other settings on your still and sweep recordings, then put the best
values in your config:

```bash
python eval/jitter.py runs/sim_still.jsonl --min-cutoff 0.5 --beta 10
```

## 2. Real xArm (label: real xArm)

Before the first run:

- The hardware emergency stop is within reach of a second person.
- The workspace inside the arm's reach is clear.
- The arm starts in a pose inside `safety.absolute_limits_deg`; the program
  refuses to start otherwise. Set it with UFACTORY Studio if needed.
- Make a copy of the config with lower limits for the first run, e.g.
  `max_joint_speed_deg_s: 10` and `range_from_start_deg: {pan: 20, lift: 10, roll: 30}`,
  and the correct `arm.ip` and `arm.num_joints`.
- Run in simulation with the same config first and check the directions
  (`control.*_sign`) in the sim view.

**Stop checks (pass/fail, write them down):** with the arm engaged and moving
slowly, check that (a) a fist holds the arm, (b) a second hand stops it,
(c) space stops it, (d) `e` triggers the emergency stop, (e) pulling your hand
out of view stops new motion.

```bash
gesturearm --real --config my-real.yaml --log runs/real_stopchecks.jsonl
```

**Sweep (latency, tracking):** engage and sweep slowly for 20 s.

```bash
gesturearm --real --config my-real.yaml --log runs/real_sweep.jsonl --max-frames 600
```

```bash
python eval/latency.py runs/real_sweep.jsonl | tee results/real_latency.txt
```

```bash
python eval/arm_tracking.py runs/real_sweep.jsonl | tee results/real_tracking.txt
```

```bash
python eval/arm_tracking.py runs/sim_sweep.jsonl | tee results/sim_tracking.txt
```

## 3. Fill the table and keep the evidence

Copy each number from `results/*.txt` into the matching README row. Commit the
`results/*.txt` files and the `runs/*.jsonl` logs they came from (move the
logs into `results/logs/`, since `runs/` is git-ignored), so every number can be
traced to a log in the repo. Write the date, camera, lighting and xArm model
next to the table.

## 4. New demo video

The current video (`docs/demo.mp4`) shows the original 2024 version. Record a
new one of v2 on the real arm showing the clutch (open palm / fist), the
two-hands stop and the overlay, and add it next to the old one rather than
replacing it. Until then, do not describe v2 features as shown in a video.

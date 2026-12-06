# Learning notes

One section per v2 milestone: what was built, and the idea behind it, written
so that someone new to robotics software can follow.

## Milestone 1: Read the old code before you change it

**What was done.** The three 2024 scripts were moved into `legacy/` without
editing a single line, and the new code was written as a separate package in
`src/gesturearm/`.

**Why keep the old code untouched?** The demo video was made with it. If the
old files were "fixed in place", nobody could re-run what the video shows or
compare old and new behaviour. A clean `git mv` also keeps the file history.

**Reading code against the documentation.** The most useful hour of the
project was reading the legacy code next to the xArm SDK source. Two lines
looked fine on their own:

```python
x_angle = np.interp(x_normalized, [-1, 1], [-360, 360]) * DEGREES_TO_RADIANS
arm.set_servo_angle(angle=[x_angle, y_angle], speed=SPEED, wait=False)
```

but `x_normalized` runs from -100 to 100, so `np.interp` clips almost every
value to ±360; and the SDK treats angles as **degrees** unless you pass
`is_radian=True`, so ±360° became ±6.28 "degrees". Neither bug throws an
error. Lessons: unit mistakes are silent, so write the unit into names and
comments (`speed_deg_s`), and pass unit flags explicitly instead of trusting
defaults. The full list is in `docs/legacy-bugs.md`.

## Milestone 2: A safety layer between your code and the motors

**What was done.** `safety.py` holds a `SafeArm` that every command must pass
through, a `SimArm` that has exactly the same methods as the real wrapper,
and a numpy-only sim view. The real arm needs `--real` and a typed confirmation.

**Defence in depth.** No single check is trusted. A command is refused or
shrunk by, in order: a stop/e-stop latch, the controller's own error flag, a
rate limit, a queue check, joint limits, a per-step speed limit and a deadband.
If any of these has a bug, the others still limit the damage.

**Clamp, then limit the step.** Clamping keeps the target inside the allowed
window, but a target can still jump from one edge of the window to the other
in one frame (for example when MediaPipe mistakes a sleeve for a hand). So the
step from the last command is capped at `max_speed / command_rate`: at
30 °/s and 10 commands/s no joint moves more than 3° per command, whatever the
input does.

**Why a window around the start pose?** Absolute limits alone do not know
where the arm is. If the arm started outside them, the first clamped command
would pull it toward the limit. v2 builds the window around wherever the arm
is when the program starts, intersects it with absolute limits, and refuses to
start if a driven joint is outside them. Joints that are not driven are locked.

**Latches.** A stop does not undo itself when its cause goes away. After two
hands are seen, the arm stays stopped until a person presses `r`; an emergency
stop needs a restart. Robots should fail into a state a human has to leave on
purpose.

**Same interface, two backends.** `SimArm` and `XArmReal` both implement
`ArmInterface`. Everything above them (controller, safety, UI) cannot tell the
difference, which is what makes it possible to test the whole stack without
hardware, and makes "simulation by default" cheap.

## Milestone 3: Filtering, hysteresis and a clutch

**What was done.** A YAML config and CLI; a One Euro filter on the landmarks;
a gesture classifier with hysteresis and debouncing; a controller state
machine with a clutch, a two-hands stop and a hand-lost timeout; and an
on-screen overlay showing the state.

**The One Euro filter** (Casiez, Roussel & Vogel, CHI 2012). Landmarks jitter
by a few pixels even when the hand is still. A plain low-pass filter removes
jitter but adds lag; a low cutoff is smooth but slow, a high cutoff is fast but
shaky. The One Euro filter changes its cutoff with speed:

```
cutoff = min_cutoff + beta * |speed|
alpha  = 1 / (1 + 1 / (2 * pi * cutoff * dt))
x_hat  = alpha * x + (1 - alpha) * x_hat_previous
```

Still hand: low cutoff, smooth. Fast hand: high cutoff, little lag. Two knobs:
lower `min_cutoff` until the still hand stops shaking, then raise `beta` until
fast motion stops lagging. `beta` depends on the units: landmarks are in image
fractions (0-1), so speeds are small numbers and `beta` ends up around 10-20,
not the 0.0-something seen in examples that use pixels.

**Hysteresis.** Classifying "is this finger straight?" with one threshold
flickers whenever the value sits near it. With two thresholds (straight above
1.55, curled only below 1.30), noise inside the band cannot flip the answer.
Your home thermostat does the same.

**Debouncing.** Even after hysteresis, a single bad frame could flip the
gesture. A new gesture is only accepted after it has been seen for
`confirm_frames` frames in a row: about 130 ms at 30 fps.

**The clutch.** Mapping the hand's absolute position to the arm's absolute
angle (as in 2024) means the arm jumps as soon as the hand appears, and your
arm's comfortable range limits the robot's range. v2 works like lifting a
mouse: an open palm engages and records "hand here = arm here"; after that the
arm moves by the hand's *change* in position. Make a fist, move your hand back,
open it, and keep going.

**State machines make behaviour checkable.** Writing the controller as four
named states with explicit transitions (see `docs/architecture.md`) makes
questions like "can the arm move while stopped?" answerable by reading one
function, and testable one transition at a time.

## Milestone 4: Testing a robot without the robot

**What was done.** 56 pytest tests, a GitHub Actions workflow, and four eval
scripts that compute latency, jitter, gesture accuracy and arm tracking from
session logs.

**Fake clocks.** Rate limits and timeouts depend on time. The safety layer and
the simulator take a `clock` function, so tests pass a fake clock and step it
by exactly 1/30 s. Tests run in about a second and never flake.

**Fakes for the SDK.** The test `FakeXArmAPI` copies the method signatures
from the SDK source and records every call. The test then checks that
`set_servo_angle` gets `is_radian=False`, `wait=False` and the capped speed,
which are exactly the things that went wrong in 2024, without a network or an
arm.

**Synthetic data: useful for tests, useless as results.** `synthetic.py`
generates hands of known shape and position, so a test can say "the arm must
end at -9°" and check it. But those numbers say how the code behaves on
made-up input, not how well the system works. The eval scripts therefore tag
synthetic runs as `SYNTHETIC input - do not report`, and the tests check that
the tag is there.

**Logs as evidence.** Every run can write a JSON-lines log that includes the
raw landmarks. A log recorded once with a real camera can be replayed through
different filter settings (`eval/jitter.py --beta ...`), and every number in
the README can point back to the file it came from.

## Milestone 5: Reporting results honestly

**What was done.** A new README, an MIT licence crediting the original team,
an architecture diagram, and `RUN_EVAL.md`.

**Empty cells are better than invented ones.** The results table ships with
`…` in every cell. Each cell can only be filled by running the command in
RUN_EVAL.md and copying the script's output, and each column says whether the
number came from the simulator or the real xArm. Someone reading the table
can then re-run the script on the committed log and get the same number.

**Say what the video shows, and nothing more.** The demo video is of the 2024
version. The README caption says so, and v2 features (clutch, two-hands stop,
filter) are not described as shown in it until a new video is recorded.

**Credit.** The 2024 version was a team project; the README, LICENSE and
`legacy/` keep the names of everyone who built it.

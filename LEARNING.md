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

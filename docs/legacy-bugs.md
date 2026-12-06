# What v2 fixes in the 2024 code

Found by reading `legacy/gesture.py`, `legacy/movement.py` and `legacy/rotation.py`
against the xArm-Python-SDK source (1.18.12). The legacy files are kept exactly
as they were. These findings come from reading the code, not from re-running
it on the arm, and the code that was filmed in 2024 may not have matched this
repo exactly.

| # | Where | What the code does | Effect | v2 |
|---|-------|--------------------|--------|----|
| 1 | `map_coordinates_to_angles` (gesture.py, movement.py) | Normalises the wrist to ±100, then `np.interp(x, [-1, 1], ...)` | Any wrist position more than ~5 px (of 1024) from the centre saturates at the end of the range, so each joint flips between two values instead of tracking smoothly | Linear relative mapping with configurable gains (`control.*_gain_deg`) |
| 2 | same | Converts the angle to **radians**, then calls `set_servo_angle` without `is_radian=True` | The SDK defaults to **degrees** (`XArmAPI(is_radian=False)`), so the ±360° / ±100° range became about ±6.3° on J1 and ±1.7° on J2 | Degrees everywhere; `is_radian=False` passed explicitly on every call |
| 3 | gesture.py, fist branch | `set_servo_angle(angle=[±180, 0, 0, 0, 0, 0, 0], wait=True)` | A fist sends J1 to ±180° and **every other joint to 0°** in one large move, and `wait=True` freezes the camera loop until it finishes | Removed. A fist now releases the clutch (arm holds still) |
| 4 | rotation.py | `angle=[0, 0, 0, 0, 0, servo_angle, 0]` | Moving the wrist also drives J1-J5 and J7 to 0° | Only the driven joints move; the others are locked at their start angle |
| 5 | rotation.py | `np.interp(rotation, [-180, 180], [-360, 360])` | Doubles the palm angle, asking for up to ±360° on J6 | Gain 1.0 by default, clamped to a window around the start pose |
| 6 | all | No joint limits, speed cap, rate limit or stop other than closing the window | One bad landmark frame could send a large move | `safety.py`: limits, step/speed cap, rate limit, deadband, stop and e-stop latches |
| 7 | all | A motion command every camera frame (~30/s) with `wait=False` | Commands queue up in the controller, so the arm lags further and further behind | At most `command_rate_hz` commands per second, and none while more than `max_queued_commands` are waiting (`get_cmdnum`) |
| 8 | gesture.py | `max_num_hands=2` and a command per detected hand | Two hands send conflicting commands in the same frame | Two hands in view = stop |
| 9 | is_hand_closed / is_hand_open | `tip.y > pip.y` | Only works with the hand upright; a sideways hand is misread | Rotation- and scale-invariant tip/MCP distance ratio with hysteresis |
| 10 | all | Arm connected and enabled at import time | Importing the file moves the arm into motion state | Real arm only with `--real` plus a typed confirmation |

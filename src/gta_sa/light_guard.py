"""Camera-only red-light guard on top of the learned policy (2026-12-13).

In v15 round 1, the AI ran 32 reds in its DAgger drives; in 28 of them the camera
had seen the red (red memory ~1.0 over the last 4 s) and the teacher said brake,
but the policy coasted or cruised through: it has no precise sense of where to
stop. Production driver assistance layers rules like this over learned driving.
The guard uses only what a real car has: the light memory from the dash camera
and the road camera's distance to the junction, plus the car's own speed.

With a red remembered and a junction within GUARD_RANGE_M, the car crawls (at most
RED_APPROACH_MPS, as the teacher) and may go no faster than it
can still stop at the light's stop point (calibrated from the estimate) at GUARD_DECEL_MPS2;
above that the guard brakes, near it throttle is dropped. Green memory (the light
changed) or a far / unknown junction leaves the policy alone.
"""
from __future__ import annotations

import math

import numpy as np

RED_ON = 0.6                 # red memory above this: a red is ahead
GREEN_OFF = 0.4              # green memory above this: it has turned green, no guard
# Calibration (v15 recordings, 19k moving steps with a light ahead): the road camera's
# junction estimate reads late close in (25-28 m when the light is 6-7 m ahead), so
# it is mapped to the 25th percentile of the true distance to the light point, i.e.
# the guard assumes the light is as close as it is in 3 of 4 such frames.
CAL_ESTIMATE_M = (0.0, 16.0, 17.0, 19.0, 21.0, 23.0, 25.0, 27.0, 29.0, 31.5, 34.5, 38.0, 50.0, 60.0)
CAL_LIGHT_P25_M = (0.0, 2.2, 5.5, 6.8, 8.6, 8.9, 11.3, 13.7, 16.2, 18.2, 22.1, 26.0, 30.3, 60.0)
STOP_BEFORE_LIGHT_M = 3.0    # the teacher's stop point (LIGHT_STOP_BEFORE_M)
GUARD_RANGE_M = 55.0         # junction estimate beyond this: too far / unknown
GUARD_DECEL_MPS2 = 2.5
MARGIN_MPS = 0.7
RED_APPROACH_MPS = 5.0       # as the teacher (teacher_drive.RED_APPROACH_MPS): crawl towards a red

BRAKE, COAST = 5, 0
THROTTLE_ONLY = (1, 2)       # straight throttle actions the guard turns into coasting
# Stopped: the guard does nothing; setting off is the policy's call (it learned the
# teacher's waiting at reds). A hold-at-red rule (red memory >= 0.3 while stopped,
# 2026-12-14) left the car parked at greens in 12 of 13 held-out drives: red memory
# stays on at 54% of stopped green steps (cross-street reds, the light out of frame).
STOPPED_MPS = 1.0


def light_distance(junction_m: float) -> float:
    """Calibrated (conservative) distance to the light point for a junction estimate."""
    return float(np.interp(junction_m, CAL_ESTIMATE_M, CAL_LIGHT_P25_M))


def allowed_speed(junction_m: float) -> float:
    """Highest speed from which the car still stops at the light's stop point."""
    return math.sqrt(2.0 * GUARD_DECEL_MPS2 * max(0.0, light_distance(junction_m) - STOP_BEFORE_LIGHT_M))


def guard(action: int, red_memory: float, green_memory: float, junction_m: float,
          speed_mps: float) -> int:
    """The policy's ``action``, or a brake / coast when it would run a remembered red."""
    if green_memory >= GREEN_OFF:
        return action
    if speed_mps < STOPPED_MPS or red_memory < RED_ON:
        return action
    if not math.isfinite(junction_m) or junction_m > GUARD_RANGE_M:
        return action
    v_max = min(allowed_speed(junction_m), RED_APPROACH_MPS)
    if speed_mps > v_max + MARGIN_MPS:
        return BRAKE
    if speed_mps > v_max - MARGIN_MPS and action in THROTTLE_ONLY:
        return COAST
    return action

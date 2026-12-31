"""Traffic-light rule for the map-localised mode (2026-12-22): the map says WHERE the light is, the
camera says WHICH COLOUR it shows (signal_filter.py adds the known timing of the cycle).

The camera-only rules (light_guard, RedHold, FalseRed) work from a junction-distance estimate that
reads ~25 m when the light is 7 m away, so they stop short, crawl over the line or stand at reds
that are not ours. Here the distance is exact, and:
 - no mapped light ahead: a red in the picture is not ours, ignore it;
 - not green: brake along a curve to a point STOP_BEFORE_M short of the light and wait there (closer
   in, the light leaves the top of the picture and its green goes unseen);
 - set off when it is green and will stay green long enough to get across.
The light's true phase from the game is never used.
"""
from __future__ import annotations

import math
from typing import Optional

from .light_guard import RED_APPROACH_MPS
from .signal_filter import SignalFilter

# 14 m (2026-12-22, was 8): replayed game waits (tools/release_replay.py) left into a red in 11 of 36
# departures from 5-15 m and 0 of 8 from 15-25 m; the camera tells green from red better there.
STOP_BEFORE_M = 14.0
# Replay of 247 game waits: 0.65 / 0.5 left into a red in 16% of departures, 0.8 / 0.3 in 7%.
GO_P = 0.8                   # certainty of green needed to set off from a stop
GO_RED_P = 0.3               # ... and at most this chance of red on arrival
RELAX_S = (15.0, 40.0)       # waiting longer than this: GO_P eases down to 0.5 (never leaves blindly at once)
STOP_AGAIN_P = 0.55          # on the way to the line and this sure of red: stop after all
# ... also close to the line (1 m; was 7): traffic stopped the car 5 m short of it after it had set off, the
# light changed and it crept over at red (simulator, 2026-12-22). The light point lies ~7 m before the junction.
LATE_MIN_M, LATE_DECEL_MPS2, LATE_RED_P = 1.0, 4.0, 0.6
LINE_MARGIN_M = 0.5
DECEL_MPS2 = 3.0
APPROACH_M = 20.0            # within this of the stop point: at most RED_APPROACH_MPS
STOP_ZONE_M = 1.5            # this close to the stop point: stop
MAX_DECEL_MPS2 = 7.0         # a stop before the light that needs more than this: carry on through
# Setting off: not red when the car GETS there (2026-12-22; was a flat 2 s, but 14 m from a standstill
# take over 4 s, so late starts crossed just after the change).
START_LAG_S, START_ACCEL_MPS2 = 0.5, 3.0
# The policy pulls away gently (4 s from first motion to a line 14 m ahead, two thirds of a green): leaving
# a light, straight on and with nothing in front, the car gets this pedal up to LAUNCH_TO_MPS.
LAUNCH_PEDALS, LAUNCH_TO_MPS = (0.6, 0.4), 5.5       # +8 and +2 m/s2 in turn
SURE_GREEN_P = 0.95          # the clock is this sure of green: a camera reading red does not count against it
CAMERA_MIN_M = 6.0           # closer than this the camera reads green as amber or nothing (signal_filter.py)
HOLD_MAX_S = 45.0            # two whole cycles: the reading must be wrong, go on
NEW_LIGHT_JUMP_M = 8.0


def arrival_s(dist_m: float, speed_mps: float) -> float:
    """Seconds to the light when pulling away now."""
    v = max(0.0, speed_mps)
    run = (math.sqrt(v * v + 2.0 * START_ACCEL_MPS2 * max(0.0, dist_m)) - v) / START_ACCEL_MPS2
    return run + (START_LAG_S if v < 0.5 else 0.0)


class MapLightRule:
    """``update`` -> (speed cap, stop now, colour): colour "go" / "stop", None = no light of ours."""

    def __init__(self):
        self.filter = SignalFilter()
        self.key: Optional[tuple[int, float]] = None
        self.holding = self.committed = False
        self.stand_s = 0.0

    def _forget(self) -> None:
        self.filter.new_light()                      # the clock itself is the same for every light
        self.key, self.holding, self.committed, self.stand_s = None, False, False, 0.0

    def new_drive(self, elapsed_s: float) -> None:
        """Next drive, this many seconds after the last ``update``: only the clock is kept."""
        self._forget()
        self.filter.new_drive(elapsed_s)

    def _doubt(self, green: float, dist: float) -> bool:
        return green < SURE_GREEN_P and dist > CAMERA_MIN_M and self.filter.against_green

    def launch_pedal(self, speed_mps: float, cap_mps: float, step: int) -> Optional[float]:
        """Pedal for pulling away from a light we stood at (None = not now)."""
        if self.committed and self.stand_s > 0.0 and speed_mps < LAUNCH_TO_MPS and cap_mps > speed_mps + 2.0:
            return LAUNCH_PEDALS[step % len(LAUNCH_PEDALS)]
        return None

    def update(self, probs, light: Optional[tuple[int, float]], speed_mps: float,
               dt: float) -> tuple[float, bool, Optional[str]]:
        speed = max(0.0, speed_mps)
        if light is None or not math.isfinite(light[1]) or light[1] <= 0.0:
            if self.key is not None:
                self._forget()
            self.filter.update(None, math.nan, dt, speed)
            return math.inf, False, None
        group, dist = light
        if self.key is None or self.key[0] != group or dist > self.key[1] + NEW_LIGHT_JUMP_M:
            self._forget()
        self.key = (group, dist)
        self.filter.set_group(group)
        green, amber, red = self.filter.update(probs, dist, dt, speed)
        if self.holding:
            self.stand_s += dt
            go_p = GO_P - (GO_P - 0.5) * min(1.0, max(0.0, (self.stand_s - RELAX_S[0]) / (RELAX_S[1] - RELAX_S[0])))
            if self.stand_s >= HOLD_MAX_S or (
                    green > go_p and self.filter.ahead(arrival_s(dist, speed))[2] < GO_RED_P and not self._doubt(green, dist)):
                self.holding, self.committed = False, True
                return math.inf, False, "go"
            return 0.0, True, "stop"
        can_stop = speed * speed / (2.0 * max(dist - 1.0, 0.1)) <= MAX_DECEL_MPS2
        if self.committed:
            # Also when it will have changed by the time the car gets there: slow starts on a late
            # green crossed at red (simulator, 2026-12-22).
            room = dist - LINE_MARGIN_M
            late = ((speed < 0.5 or dist > LATE_MIN_M and speed * speed <= 2.0 * LATE_DECEL_MPS2 * room)
                    and (self.filter.ahead(arrival_s(dist, speed))[2] > LATE_RED_P
                         or self._doubt(green, dist)))
            if (late or red > STOP_AGAIN_P and can_stop and dist > 4.0) and self.stand_s < HOLD_MAX_S:
                self.committed, self.holding = False, True
                return 0.0, True, "stop"
            return math.inf, False, "go"
        room = dist - STOP_BEFORE_M
        # what the light shows when the car gets there decides, not what it shows now
        red_on_arrival = float(self.filter.ahead(dist / max(speed, 3.0))[2])
        if (red < 0.5 and red_on_arrival < 0.5 and green + amber > 0.5) or not can_stop:
            self.committed = not can_stop or (room < STOP_ZONE_M and speed > 2.0)
            return math.inf, False, "go"
        if room < STOP_ZONE_M:
            self.holding, self.stand_s = True, 0.0
            return 0.0, True, "stop"
        cap = math.sqrt(2.0 * DECEL_MPS2 * room)
        return (min(cap, RED_APPROACH_MPS) if room < APPROACH_M else cap), False, "stop"

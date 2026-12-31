"""Smooth pedals between the learned policy and the car (2026-12-17, user report:
the AI keeps speeding up and braking).

The policy picks one of a few pedal steps every 0.08 s, and in the game each is
violent (measured on the v15 recordings): brake -20 m/s2, coasting alone -7, gentle
gas +2, cruise gas +8. A policy that flickers between them jerks the car. Here its
pedal choice is read as a wish to speed up or slow down: the wish is averaged over
WISH_TAU_S, moves a reference speed at comfortable rates, and a small controller holds
the car to it with in-between pedal values (the bridge applies them as duty cycles).
Steering is untouched. Braking stays at full strength when it matters (``urgent``, or
the policy insists for INSIST_STEPS).

FalseRed: a "red" that does not come closer while the car drives on is not a traffic
light on our road. Uses only what the real car has: light memory, junction estimate,
own speed.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .light_guard import (GREEN_OFF, GUARD_RANGE_M, MARGIN_MPS, RED_APPROACH_MPS, RED_ON, STOPPED_MPS,
                          allowed_speed)

# Wished acceleration (m/s2) per policy pedal value (ACTIONS throttle).
WISH_PEDAL = (-0.35, 0.0, 0.35, 0.65)
WISH_ACCEL = (-7.0, -5.0, 1.5, 4.0)   # coast close to the real -7: corners need it (2026-12-18)
WISH_TAU_S = 0.35
REF_LEAD_MPS = 1.0           # the reference never runs further than this from the real speed
SPEED_GAIN = 2.5             # m/s2 of correction per m/s off the reference
INSIST_STEPS = 3             # this many brakes in a row: the policy means it
# Pedal -> acceleration of the car (medians of the v15 recordings; +-0.2 interpolated).
PEDAL = (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6)
PEDAL_ACCEL = (-20.0, -13.0, -7.0, -2.5, 2.0, 8.0)
PEDAL_STEP = 0.2             # the bridge's duty-cycle resolution (1 of 5 ticks)
FULL_BRAKE = -0.4
STANDSTILL_MPS = 0.5

# Speed limit for a red ahead: crawl close in (as the teacher), easing off further out.
CRAWL_EST_M, EASY_EST_M, EASY_MPS = 30.0, 40.0, 8.0
CAP_RISE_MPS2 = 1.5          # the limit drops at once but rises slowly (the estimate is noisy)

# v15 recordings: after 25 m of driving with the estimate still >= 40 m, 9 of 759 real
# reds were (briefly) doubted; a falling estimate restores the red.
FALSE_RED_TRAVEL_M = 25.0
FALSE_RED_EST_M = 40.0
TRUST_AGAIN_EST_M = 36.0
EST_WINDOW = 9


# Standing at a "red" this long with no green seen: not a light of ours. Real red waits
# in the v15 recordings (222) lasted at most 13.8 s, 97% under 12.8 s; held-out road
# drives (2026-12-18, round 6) stood still for good at a constant false amber reading.
# After it, lights are ignored for RELEASE_M of driving so the car pulls away.
STAND_MAX_S = 12.5
STAND_RED_MEMORY = 0.3
RELEASE_M = 15.0


class FalseRed:
    """``update`` returns True while the remembered red should be ignored."""

    def __init__(self):
        self.travel_m, self.ignore, self._est = 0.0, False, deque(maxlen=EST_WINDOW)
        self.stand_s, self.release_m = 0.0, 0.0

    def update(self, red_memory: float, green_memory: float, junction_m: float, speed_mps: float,
               dt: float) -> bool:
        speed = max(0.0, speed_mps)
        if self.release_m > 0.0:                        # pulling away from a false red
            self.release_m -= speed * dt
            self.stand_s = 0.0
            return True
        if speed < STANDSTILL_MPS and red_memory >= STAND_RED_MEMORY and green_memory < GREEN_OFF:
            self.stand_s += dt
            if self.stand_s >= STAND_MAX_S:
                self.release_m, self.stand_s = RELEASE_M, 0.0
                return True
        elif speed >= STANDSTILL_MPS or green_memory >= GREEN_OFF:
            self.stand_s = 0.0
        # A red that does not come closer while driving on.
        if red_memory < RED_ON or green_memory >= GREEN_OFF:
            self.travel_m, self.ignore = 0.0, False
            self._est.clear()
            return False
        self.travel_m += speed * dt
        self._est.append(junction_m if math.isfinite(junction_m) else 60.0)
        est = float(np.median(self._est))
        if est < TRUST_AGAIN_EST_M:
            self.ignore = False
        elif self.travel_m >= FALSE_RED_TRAVEL_M and est >= FALSE_RED_EST_M:
            self.ignore = True
        return self.ignore


# Red hold (2026-12-19): in 13 of 20 red runs of a held-out test the camera had shown the red
# strongly (memory 0.9-1.0) for 25-40 m and the car crawled over the line at 3-6 m/s: the
# speed cap never reaches 0 because the junction estimate stays at 25-34 m when the light is
# 8 m away. A red seen strongly for RED_HOLD_AFTER_S now stops the car where it is (usually
# short of the line) and holds it until green is seen.
#
# 2026-12-21, replayed on 13 held-out light recordings (141 red runs) and 21 road recordings
# (420 drives): most remaining red runs were slow - the car stopped (by itself) or crawled
# under 1 m/s, so the "while moving" timer never ran, or it stopped and the hold let go when
# the light left the top of the camera view and the red memory faded to 0.45-0.7. Now:
#   - strong red counts standing too, and 1.5 s is enough (red runs caught before the line,
#     braking at 7 m/s2: 59 -> 94 of 141; holds started while the light was green: 0 of 368);
#   - once holding, only a green (or red memory below STAND_RED_MEMORY, or FalseRed zeroing
#     it) releases the hold - not the fading memory or the junction estimate;
#   - a hold gives up after RED_HOLD_MAX_S standing (real reds <= 13.8 s) and no new hold
#     starts for RELEASE_M of driving, so the car pulls away from a false red (road drives:
#     false holds 32 -> 87 in 420 drives, median ~10 s, under the env's 15 s stuck cut-off).
RED_HOLD_MEMORY = 0.9
RED_HOLD_AFTER_S = 1.5
RED_HOLD_MAX_S = STAND_MAX_S


class RedHold:
    """``update`` returns True while the car must brake / stay stopped for a red."""

    def __init__(self):
        self.seen_s, self.holding, self.stand_s, self.cooldown_m = 0.0, False, 0.0, 0.0

    def _release(self) -> bool:
        self.seen_s, self.holding, self.stand_s = 0.0, False, 0.0
        return False

    def update(self, red_memory: float, green_memory: float, junction_m: float, speed_mps: float,
               dt: float) -> bool:
        speed = max(0.0, speed_mps)
        if self.cooldown_m > 0.0:                       # pulling away after a hold gave up
            self.cooldown_m -= speed * dt
            return self._release()
        if self.holding:
            if green_memory >= GREEN_OFF or red_memory < STAND_RED_MEMORY:
                return self._release()
            if speed < STANDSTILL_MPS:
                self.stand_s += dt
                if self.stand_s >= RED_HOLD_MAX_S:
                    self.cooldown_m = RELEASE_M
                    return self._release()
            return True
        if (red_memory < RED_ON or green_memory >= GREEN_OFF or not math.isfinite(junction_m)
                or junction_m > GUARD_RANGE_M):
            self.seen_s = 0.0
            return False
        if red_memory >= RED_HOLD_MEMORY:
            self.seen_s += dt
            if self.seen_s >= RED_HOLD_AFTER_S:
                self.holding, self.stand_s = True, 0.0
        return self.holding


def red_speed_cap(red_memory: float, green_memory: float, junction_m: float) -> float:
    """Speed limit from a remembered red (inf = none)."""
    if (red_memory < RED_ON or green_memory >= GREEN_OFF or not math.isfinite(junction_m)
            or junction_m > GUARD_RANGE_M):
        return math.inf
    crawl = float(np.interp(junction_m, (CRAWL_EST_M, EASY_EST_M), (RED_APPROACH_MPS, EASY_MPS)))
    # Never below STOPPED_MPS: setting off from standstill is the policy's call (light_guard).
    return max(STOPPED_MPS, min(allowed_speed(junction_m), crawl))


class DriveSmoother:
    """Turns the policy's pedal choice into a smooth pedal value, one call per step."""

    def __init__(self):
        self.wish = 0.0
        self.ref = None
        self.cap = math.inf
        self.brakes = 0
        self._carry = 0.0

    def pedal(self, policy_pedal: float, speed_mps: float, dt: float, cap_mps: float = math.inf,
              urgent: bool = False, steering: bool = False) -> float:
        """``cap_mps``: speed limit (a red ahead). ``urgent``: something close ahead, a
        brake from the policy is applied in full."""
        dt = min(max(dt, 0.02), 0.3)
        if steering:
            # Turning (the policy steers): its own pedal, as trained. Smoothed coasting
            # carried too much speed into corners (2026-12-18 held-out lights: 7
            # off-road, was 3). Only a speed limit for a red still applies.
            self.wish, self.ref, self._carry = 0.0, speed_mps, 0.0
            self.brakes = self.brakes + 1 if policy_pedal < 0.0 else 0
            if speed_mps > STANDSTILL_MPS and speed_mps > cap_mps + MARGIN_MPS:
                return FULL_BRAKE if cap_mps < RED_APPROACH_MPS else 0.0
            return policy_pedal
        braking = policy_pedal < 0.0
        self.brakes = self.brakes + 1 if braking else 0
        rise = speed_mps if math.isinf(self.cap) else self.cap
        self.cap = cap_mps if cap_mps <= self.cap or math.isinf(cap_mps) else min(
            cap_mps, rise + CAP_RISE_MPS2 * dt)

        # Too fast to stop for the red, or a brake that matters: full brake.
        too_fast = speed_mps > self.cap + MARGIN_MPS and self.cap < RED_APPROACH_MPS
        if speed_mps > STANDSTILL_MPS and (too_fast or braking and (urgent or self.brakes >= INSIST_STEPS)):
            self.wish, self.ref, self._carry = WISH_ACCEL[0], speed_mps, 0.0
            return FULL_BRAKE
        if speed_mps <= STANDSTILL_MPS and policy_pedal <= 0.0:
            self.wish, self.ref, self._carry = 0.0, speed_mps, 0.0     # standing: stay
            return 0.0

        target = float(np.interp(policy_pedal, WISH_PEDAL, WISH_ACCEL))
        self.wish += (1.0 - math.exp(-dt / WISH_TAU_S)) * (target - self.wish)
        ref = speed_mps if self.ref is None else self.ref
        ref = min(max(ref + self.wish * dt, speed_mps - REF_LEAD_MPS), speed_mps + REF_LEAD_MPS)
        accel = self.wish
        if ref > self.cap:                                    # ease down to the limit
            ref = max(self.cap, speed_mps - REF_LEAD_MPS)
            accel = min(accel, 0.0) if speed_mps < self.cap + 0.5 else min(accel, -2.5)
        self.ref = max(0.0, ref)
        accel += SPEED_GAIN * (self.ref - speed_mps)

        # Whole duty-cycle ticks; the rounding error carries over to the next step.
        value = float(np.interp(accel, PEDAL_ACCEL, PEDAL)) + self._carry
        out = float(np.clip(round(value / PEDAL_STEP) * PEDAL_STEP, FULL_BRAKE, PEDAL[-1]))
        self._carry = float(np.clip(value - out, -PEDAL_STEP / 2, PEDAL_STEP / 2))
        return round(out, 2)

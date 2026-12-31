"""Keep a gap to what the front lidar sees (traffic, 2026-12-22).

Never uses the game's own list of cars and pedestrians. The policy's 16 rays have one beam to the
front and the next at 45 degrees: 53 of 63 simulated hits were pedestrians stepping in between
them. With traffic on, the game script and the simulator also send ``front_fan``: beams at
FAN_ANGLES_DEG, metres to the first hit (FAN_RANGE_M = clear, -1 = failed). The policy does not see
the fan, only this rule does.
A hit counts when it lies within PATH_HALF_M of the MAPPED lane at that distance, so a wall outside
a bend is ignored.
"""
from __future__ import annotations

import math

from .schema import RAY_ANGLES_DEG, RAY_PROBES

FAN_ANGLES_DEG = (-50.0, -35.0, -24.0, -16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0, 24.0, 35.0, 50.0)   # + = right
FAN_RANGE_M, FAN_START_M, FAN_STEPS = 25.0, 2.5, 4
FRONT = RAY_ANGLES_DEG.index(0.0)
STOP_GAP_M = 6.0             # stop with the hit this far from our centre (~3.5 m from the bumper)
GAP_DECEL_MPS2 = 3.0
PATH_HALF_M = 2.0
HARD_DECEL_MPS2 = 5.0        # needs more than this: full brake now
STAND_S, CREEP_MPS, CREEP_MIN_M = 9.0, 2.0, 4.0     # standing this long, not at a red: creep past


def front_hit_m(frame) -> float:
    """Metres from the car's centre to the first thing straight ahead (inf = clear or unknown)."""
    dist = getattr(frame, "ray_dist", ()) or ()
    if len(dist) <= FRONT:
        return math.inf
    (near, far), (near_ok, far_ok) = dist[FRONT], frame.rays[FRONT]
    (n_reach, _, n_start), (f_reach, _, f_start) = RAY_PROBES
    if near_ok == 0.0 and 0.0 <= near < 1.0:
        return n_start + near * n_reach
    hit = f_start + far * f_reach if far_ok == 0.0 and 0.0 <= far < 1.0 else math.inf
    # The far beam's first step (5 m) with the near beam clear is not something ahead of us:
    # all 10 "stuck" ends of the first version were this reading.
    return hit if hit > 7.0 or near_ok != 1.0 else math.inf


def hits(frame) -> list[tuple[float, float]]:
    """(metres ahead, metres left) of the car's centre for everything the front beams hit."""
    out = []
    fan = (getattr(frame, "extra", None) or {}).get("front_fan") or ()
    if len(fan) == len(FAN_ANGLES_DEG):
        for angle, d in zip(FAN_ANGLES_DEG, fan):
            if isinstance(d, (int, float)) and 0.0 <= d < FAN_RANGE_M:
                a = math.radians(angle)
                out.append((FAN_START_M + d * math.cos(a), -d * math.sin(a)))
    front = front_hit_m(frame)
    if math.isfinite(front):
        out.append((front, 0.0))
    return out


def gap_cap(hit_m: float) -> float:
    room = hit_m - STOP_GAP_M
    return math.inf if math.isinf(hit_m) else 0.0 if room <= 0.3 else math.sqrt(2.0 * GAP_DECEL_MPS2 * room)


class LidarGap:
    """``update`` -> (speed cap, brake hard now) for the nearest thing in our lane."""

    def __init__(self):
        self.stand_s = 0.0
        self.ahead_m = math.inf                  # nearest hit in our lane (for the recording)

    def update(self, points, path_left, speed: float, dt: float, at_red: bool = False) -> tuple[float, bool]:
        """``path_left(metres)``: how far left of straight ahead our lane is there."""
        ahead = min((f for f, left in points if abs(left - path_left(f)) <= PATH_HALF_M), default=math.inf)
        self.ahead_m = ahead
        cap = gap_cap(ahead)
        self.stand_s = self.stand_s + dt if speed < 0.5 and cap == 0.0 and not at_red else (
            self.stand_s if cap == 0.0 and speed < CREEP_MPS + 1.0 else 0.0)
        if cap == 0.0 and self.stand_s > STAND_S and ahead > CREEP_MIN_M:
            return CREEP_MPS, False
        hard = cap == 0.0 or speed * speed / (2.0 * max(0.1, ahead - STOP_GAP_M)) > HARD_DECEL_MPS2
        return cap, hard

    def of(self, env, frame, speed: float, dt: float, at_red: bool = False) -> tuple[float, bool]:
        lane, target = getattr(env, "_lane", None), getattr(env, "_lane_target_left", None)
        points = hits(frame)
        if not points or lane is None or target is None or not frame.position:
            path = lambda m: 0.0
        else:
            from .env import _xy
            x, y = _xy(frame.position)
            fx, fy = frame.forward[:2]

            def path(m):
                px, py = env.road_map.lane_point_ahead(lane, x, y, m, target)
                return (px - x) * -fy + (py - y) * fx
        return self.update(points, path, speed, dt, at_red)

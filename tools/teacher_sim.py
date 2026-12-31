"""Offline check of the teacher's steering on a car model fitted to its own recordings
(2026-12-18, data/v15 teacher drives, 70k steps):

  * steering acts with a dead time: the turning rate peaks 3 steps (~0.25 s) after a
    command (correlation 0.64 at lag 3, 0.51 at 2, 0.44 at 4);
  * steady turning rate per steering level and speed (deg/s, median of 4+ held steps):
        speed      2-5   5-8   8-11  11-15 m/s
        half lock  16.5  25.5  32.7  28.5
        full lock  47.5  73.8  112   90
  * pedal: brake -20, coast -7, gentle +2, cruise +8 m/s^2 (drive_smoother measurements).

The road is a centre-line polyline; the car follows the teacher's pure pursuit toward the
lane point ahead exactly as env._teacher does (lane offset, right-turn swing, yaw lead),
and the action is chosen by teacher_drive.choose_action - the function the game uses.
Scenarios: a long straight from a 0.6 m / 4 deg start error, a 90-degree right turn and a
90-degree left turn. Reports lane error, the worst cut toward the kerb in the turns, the
number of steering reversals and full-lock steps.

    python tools/teacher_sim.py            (prints the current teacher's scores)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gta_sa import teacher as T  # noqa: E402
from src.gta_sa.schema import ACTIONS  # noqa: E402
from src.gta_sa import teacher_drive as TD  # noqa: E402

DT = 0.084
DEAD_STEPS = 2            # command at t starts acting at t+2 and peaks at t+3
TAU_STEPS = 1.0           # first-order lag of the turning rate after the dead time
SPEEDS = np.array([3.5, 6.5, 9.5, 13.0])
HALF = np.array([16.5, 25.5, 32.7, 28.5])
FULL = np.array([47.5, 73.8, 112.0, 90.0])
ACCEL = {-0.35: -20.0, 0.0: -7.0, 0.35: 2.0, 0.65: 8.0}
LANE_HALF_W = 2.7         # lane centre to kerb (m): the right lane of a two-lane road


def yaw_ss(steer: float, v: float) -> float:
    """Steady turning rate (deg/s, + = left) for a steering command (+ = right)."""
    if steer == 0.0 or v < 0.3:
        return 0.0
    table = FULL if abs(steer) > 0.75 else HALF
    return -math.copysign(float(np.interp(v, SPEEDS, table)) * min(1.0, v / 2.0), steer)


class Road:
    """Polyline centre line; the lane is RIGHT of it (driving on the right)."""

    def __init__(self, pts):
        self.p = np.asarray(pts, float)

    def project(self, x, y):
        """(distance along, signed lateral + = left of the centre line, segment direction)."""
        best = None
        along0 = 0.0
        for a, b in zip(self.p, self.p[1:]):
            d = b - a
            L = float(np.hypot(*d))
            t = float(np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (L * L), 0.0, 1.0))
            q = a + t * d
            dist = math.hypot(x - q[0], y - q[1])
            lat = (d[0] * (y - a[1]) - d[1] * (x - a[0])) / L
            if best is None or dist < best[0] - 1e-9:
                best = (dist, along0 + t * L, lat, d / L)
            along0 += L
        return best[1], best[2], best[3]

    def point(self, s, left):
        """Point ``s`` along the centre line, ``left`` m left of it (offset per segment)."""
        for a, b in zip(self.p, self.p[1:]):
            d = b - a
            L = float(np.hypot(*d))
            if s <= L:
                u = d / L
                return a + u * s + np.array([-u[1], u[0]]) * left
            s -= L
        a, b = self.p[-2], self.p[-1]
        u = (b - a) / np.hypot(*(b - a))
        return b + u * s + np.array([-u[1], u[0]]) * left


def run(road: Road, start, heading_deg, v0, target_v, steps, lane_left=-1.35):
    """Drive ``steps``; returns per-step lateral offsets from the lane centre and the actions."""
    x, y = start
    h = math.radians(heading_deg)                 # 0 = +y (north), + = left (counter-clockwise)
    v, yaw = v0, 0.0
    queue = [0.0] * DEAD_STEPS
    errs, acts, cut = [], [], 0.0
    for _ in range(steps):
        fx, fy = -math.sin(h), math.cos(h)
        s, lat, u = road.project(x, y)
        errs.append(lat - lane_left)
        ahead = max(max(v, T.MIN_LOOKAHEAD_SPEED_MPS) * T.LOOKAHEAD_S, T.MIN_PURSUIT_AHEAD_M)
        target_left = lane_left + T.LANE_AIM_LEFT_M
        aim = road.point(s + ahead, target_left)
        heading_err = -math.degrees(math.atan2(u[0] * fy - u[1] * fx, u[0] * fx + u[1] * fy))
        road_aim = math.degrees(math.atan2(fx * (aim[1] - y) - fy * (aim[0] - x),
                                           fx * (aim[0] - x) + fy * (aim[1] - y))) - heading_err
        if road_aim < -T.RIGHT_TURN_AIM_DEG:
            aim = road.point(s + ahead, target_left + T.RIGHT_TURN_LEFT_M)
        steer_dir = T.pursuit_steer(x, y, fx, fy, aim[0], aim[1], yaw)
        lateral = T.aim_lateral(x, y, fx, fy, aim[0], aim[1], yaw)
        throttle = TD.speed_action(v, target_v, road_aim)
        a = TD.choose_action(throttle, steer_dir, road_aim, v, target_v, lateral, math.hypot(aim[0] - x, aim[1] - y))
        acts.append(a)
        pedal, steer = ACTIONS[a]
        queue.append(steer)
        cmd = queue.pop(0)
        yaw += (yaw_ss(cmd, v) - yaw) / TAU_STEPS * min(1.0, 1.0)
        h += math.radians(yaw) * DT
        v = max(0.0, v + ACCEL[pedal] * DT)
        x, y = x + fx * v * DT, y + fy * v * DT
        # kerb cut: lateral position beyond the lane's kerb side (right lane: right kerb)
        cut = max(cut, (lane_left - LANE_HALF_W) - lat)
    return np.array(errs), acts, cut


def score(errs, acts, skip=12):
    e = errs[skip:]
    steer = [ACTIONS[a][1] for a in acts]
    signs = [math.copysign(1, s) for s in steer if s != 0]
    flips = sum(a != b for a, b in zip(signs, signs[1:]))
    full = sum(abs(s) > 0.75 for s in steer)
    return {"rms_m": round(float(np.sqrt(np.mean(e ** 2))), 2), "max_m": round(float(np.max(np.abs(e))), 2),
            "flips": flips, "full_lock": full}


def scenarios():
    out = {}
    straight = Road([(0, -50), (0, 2000)])
    for v in (8.0, 13.0):
        e, a, _ = run(straight, (-1.35 + 0.6, 0.0), 4.0, v, v, 360)
        out[f"straight {v:g} m/s"] = score(e, a)
    right = Road([(0, -50), (0, 60), (60, 60)])        # north, then a right turn to the east
    left = Road([(0, -50), (0, 60), (-60, 60)])
    for name, road in (("right turn", right), ("left turn", left)):
        e, a, cut = run(road, (-1.35, 20.0), 0.0, 9.0, TD.CORNERING_SPEED_MPS + 3.0, 170)
        r = score(e, a)
        r["kerb_cut_m"] = round(cut, 2)
        out[name] = r
    return out


if __name__ == "__main__":
    for k, r in scenarios().items():
        print(f"{k:18s} {r}")

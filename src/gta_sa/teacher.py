"""Lane-keeping teacher: which way to steer to hold the centre of the lane.

GTA's AI driver follows its own path splines, so its recorded steering barely
relates to what the policy observes (correlation 0.07 with the lane offset,
-0.05 with the heading error, 2026-11-23 recording). A policy cloned from it
learned to steer at random. This teacher supplies steering labels that are a
direct function of the observation instead: predict where the car will be
relative to the lane centre a short time ahead and steer against that.

Sign conventions are the observation's: ``lane_err_m`` positive = left of the
target lane centre, ``dir_err_deg`` positive = car turned clockwise (right) of
the travel direction, ``yaw_rate_dps`` and ``turn_ahead_deg`` positive = left.
"""
from __future__ import annotations

import math
from typing import Optional

from .schema import TURN_AHEAD_M

# Look this far ahead (seconds of travel). Steering acts ~2 steps (~0.15 s)
# late and turns the car ~30 deg/s, so the prediction must reach past that lag.
LOOKAHEAD_S = 0.8
# Predicted miss below this is "close enough": drive straight. Lookahead, band and
# yaw lead were tuned on a simple car model with the measured steering rate
# (~31 deg/s) and 2-3 step lag: mean lane error ~0.13 m, worst ~0.5 m.
# 0.75 m (2026-12-18, tools/teacher_sim.py sweep): with steering sized by need, 0.5 m left a
# half-lock zig-zag (123 reversals in 30 s at 13 m/s); 0.75 m: 15, same lane error.
STEER_BAND_M = 0.75
# The heading keeps changing by the current turning rate for this long.
# Tried 0.25 s (the turning rate peaks ~0.25 s after a command): worse on the fitted car
# model (tools/teacher_sim.py, 2026-12-18) - the measured rate already lags the command.
YAW_LEAD_S = 0.15
MIN_LOOKAHEAD_SPEED_MPS = 3.0
# Pure pursuit (junctions, corners) aims at least this far ahead. At junction speeds
# 0.8 s was only 2-3 m: the teacher saw a 90-degree corner when it was already in
# it, turned too late and swung wide or ran straight over the kerb (2026-11-29).
# ~ the full-lock turning radius, so a turn starts where it has to.
MIN_PURSUIT_AHEAD_M = 6.0
# Aim this far LEFT of the lane centre. The right wheels reach the pavement
# ~1.4 m right of the centre while the left side has 2.7 m to the centre line.
TARGET_LEFT_BIAS_M = 0.0
# Freeroam (2026-11-23): on the lane centre the right wheels are only ~1.4 m from
# the kerb (less where the road narrows) while the centre line is 2.7 m away, and
# tight right turns cut the corner kerb (18 of the 40 freeroam failures). The
# guide path runs this far left of the lane centre, and further left in right turns.
LANE_AIM_LEFT_M = 0.4
RIGHT_TURN_LEFT_M = 0.8
RIGHT_TURN_AIM_DEG = 12.0
# Beyond this heading error the lane match is unreliable (junction, crossing link).
MAX_DIR_ERR_DEG = 45.0

RIGHT, STRAIGHT, LEFT = 1, 0, -1

# Steering size (2026-12-18). The car's steady turning rate per steering level, fitted on
# 70k teacher steps (tools/teacher_sim.py): half lock ~16-33 deg/s, full lock ~50-110 deg/s.
# The teacher used full lock for every correction made while coasting (there is no
# coast + half-lock action) and in every corner, so it zig-zagged: on a 13 m/s straight
# the car model reversed 82 times in 30 s. Now pure pursuit's own turning rate decides:
# full lock only when half lock cannot turn tightly enough.
YAW_SPEEDS_MPS = (3.5, 6.5, 9.5, 13.0)
HALF_LOCK_YAW_DPS = (16.5, 25.5, 32.7, 28.5)
FULL_LOCK_FACTOR = 1.25        # needed rate above this x half lock's: full lock


def half_lock_yaw_dps(speed_mps: float) -> float:
    xs, ys = YAW_SPEEDS_MPS, HALF_LOCK_YAW_DPS
    if speed_mps <= xs[0]:
        return ys[0] * max(0.0, min(1.0, speed_mps / 2.0)) if speed_mps < 2.0 else ys[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if speed_mps <= x1:
            return y0 + (y1 - y0) * (speed_mps - x0) / (x1 - x0)
    return ys[-1]


def pursuit_yaw_dps(lateral_m: float, aim_m: float, speed_mps: float) -> float:
    """Turning rate (deg/s, + = left) that pure pursuit asks for: curvature 2 * lateral /
    distance^2 at the current speed."""
    if aim_m < 0.5:
        return 0.0
    return math.degrees(speed_mps * 2.0 * lateral_m / (aim_m * aim_m))


def needs_full_lock(lateral_m: float, aim_m: float, speed_mps: float) -> bool:
    need = abs(pursuit_yaw_dps(lateral_m, aim_m, max(speed_mps, 2.0)))
    return need > FULL_LOCK_FACTOR * half_lock_yaw_dps(max(speed_mps, 2.0))


def predicted_miss(lane_err_m: float, dir_err_deg: float, speed_mps: float,
                   yaw_rate_dps: float = 0.0, turn_ahead_deg: float = 0.0) -> float:
    """Lateral distance (m, + = left) from the lane centre ``LOOKAHEAD_S`` from now."""
    d = max(speed_mps, MIN_LOOKAHEAD_SPEED_MPS) * LOOKAHEAD_S
    heading_right = dir_err_deg - yaw_rate_dps * YAW_LEAD_S
    drift = -d * math.sin(math.radians(max(-80.0, min(80.0, heading_right))))
    # A road curving left by theta over TURN_AHEAD_M puts the lane centre
    # kappa * d^2 / 2 further left at distance d.
    curve = math.radians(turn_ahead_deg) / TURN_AHEAD_M * d * d / 2.0
    return lane_err_m - TARGET_LEFT_BIAS_M + drift - curve


def lane_keep_steer(lane_err_m: float, dir_err_deg: float, speed_mps: float,
                    yaw_rate_dps: float = 0.0, turn_ahead_deg: float = 0.0) -> Optional[int]:
    """RIGHT (+1), STRAIGHT (0) or LEFT (-1); None when the lane match is unreliable."""
    if not all(map(math.isfinite, (lane_err_m, dir_err_deg, speed_mps))):
        return None
    if abs(dir_err_deg) > MAX_DIR_ERR_DEG:
        return None
    miss = predicted_miss(lane_err_m, dir_err_deg, speed_mps, yaw_rate_dps, turn_ahead_deg)
    if miss > STEER_BAND_M:
        return RIGHT
    if miss < -STEER_BAND_M:
        return LEFT
    return STRAIGHT


def aim_lateral(car_x: float, car_y: float, forward_x: float, forward_y: float,
                aim_x: float, aim_y: float, yaw_rate_dps: float = 0.0) -> float:
    """Sideways distance (m, + = left) of the aim point from where the car will be heading
    a moment from now (the turning rate carried on for YAW_LEAD_S)."""
    lead = math.radians(yaw_rate_dps * YAW_LEAD_S)
    fx = forward_x * math.cos(lead) - forward_y * math.sin(lead)
    fy = forward_x * math.sin(lead) + forward_y * math.cos(lead)
    norm = math.hypot(fx, fy) or 1.0
    return (fx * (aim_y - car_y) - fy * (aim_x - car_x)) / norm + TARGET_LEFT_BIAS_M


def pursuit_steer(car_x: float, car_y: float, forward_x: float, forward_y: float,
                  aim_x: float, aim_y: float, yaw_rate_dps: float = 0.0) -> int:
    """RIGHT / STRAIGHT / LEFT toward a lane point ahead (pure pursuit, banded).

    ``aim`` is the lane centre ``LOOKAHEAD_S`` of travel ahead along the road
    (:meth:`NaviMap.lane_point_ahead`); on a straight road this is the same rule
    as :func:`lane_keep_steer`, but it turns into sharp corners where they are.
    """
    lateral = aim_lateral(car_x, car_y, forward_x, forward_y, aim_x, aim_y, yaw_rate_dps)
    if lateral < -STEER_BAND_M:
        return RIGHT
    if lateral > STEER_BAND_M:
        return LEFT
    return STRAIGHT


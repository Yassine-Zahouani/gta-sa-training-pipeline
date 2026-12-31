"""Fast driving simulator on GTA San Andreas' own road map (2026-12-18).

Training in the game runs at real time (~12 steps/s) and crashes when traffic is on. This
simulator produces the same 46 policy inputs without the game:

  * roads, lanes, junctions and traffic-light links: the game's NODES*.DAT (NaviMap), and
    the GTASelfDriveEnv code that turns them into features (lane match, aim points,
    light ahead, teacher) - SimEnv subclasses the game env and only replaces the game;
  * the car: response fitted on 70k teacher steps in the game (tools/teacher_sim.py):
    steering dead time 2 steps, half / full lock turning rate by speed, pedal accelerations;
  * traffic lights: GTA's 32.8 s cycle (group 1 green / amber / red, group 2 offset);
  * lidar: 8 angles x 2 bands against walls along the road edges (buildings / fences past
    the pavement, with gaps) and the boxes of traffic cars and pedestrians;
  * camera detectors: the light / junction / lane detectors' outputs are resampled from
    what the real detectors produced in the game in the same situation
    (models/sim_calibration.npz, tools/sim_calibrate.py), runs of consecutive recorded
    outputs so their errors keep their timing;
  * traffic: cars that follow the lanes, stop at red lights and behind each other, and
    pedestrians on the pavements, some crossing the road.

Each episode draws the car, kerb, lidar and detector-noise parameters at random around
the measured values (domain randomisation): the policy must not depend on any one of
them, so the game's real values are inside what it has learned.

What it cannot model: buildings / poles / kerbs exactly where they are, slopes, the game's
car physics beyond the fitted response. Policies trained here are fine-tuned in the game.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import LANE_ERR_NORM_M, GTASelfDriveEnv, hide_map_lane_features
from .lidar_gap import FAN_ANGLES_DEG, FAN_RANGE_M, FAN_START_M, FAN_STEPS
from .perception import CarHealth, DetectedEntity, PerceptionFrame, TrafficLights, VehiclePosition
from .road_graph import NaviMap
from .scenarios import Scenario, get_scenario
from .schema import (ACTIONS, CAMERA_LANE_FEATURE_NAMES, KINEMATIC_DIMS, KINEMATIC_FEATURE_NAMES, LANE_OBS_NONE,
                     MAP_LANE_FEATURE_NAMES, RAY_ANGLES_DEG, RAY_PROBES, RAY_RANGES, LightMemory)

DEFAULT_CALIBRATION = Path("models/sim_calibration.npz")
SIM_SCENARIO_ID = 98

# ------------------------------------------------------------------ car model
# Fitted on 70k teacher steps (tools/teacher_sim.py docstring).
YAW_SPEEDS_MPS = np.array([3.5, 6.5, 9.5, 13.0])
HALF_LOCK_DPS = np.array([16.5, 25.5, 32.7, 28.5])
FULL_LOCK_DPS = np.array([47.5, 73.8, 112.0, 90.0])
# Turning-rate dynamics, fitted on 241k steps of v15 game drives (2026-12-18, R^2 0.90):
#   yaw[i] = a1 * yaw[i-1] + a2 * yaw[i-2] + sum_k b_k * u[i-k]
# yaw[i] = heading change from frame i to i+1 (deg/s), u[i] = steady turning rate of the
# steering sent at step i (the half / full lock tables). The command acts one step late and
# the response overshoots a little (a2 < 0). Steady gain sum(b) / (1 - a1 - a2): 0.87 / 1.0 / 1.19.
ARX_SPEEDS_MPS = np.array([4.0, 8.0, 13.0])
ARX_A = np.array([[0.581, -0.117], [0.632, -0.172], [0.720, -0.284]])
ARX_B = np.array([[0.018, 0.275, 0.214, -0.043, 0.000],
                  [0.019, 0.289, 0.265, -0.040, 0.013],
                  [0.030, 0.313, 0.309, -0.037, 0.042]])
# What the fit leaves unexplained: white noise in the turning rate, std by speed (residual
# std 6 / 9.7 / 10.9 deg/s). Only while steering: driving straight the game car holds its
# heading exactly (110 straight 2 s stretches: heading change std 0.1 deg), so the noise is
# scaled by how much steering the last steps sent.
YAW_NOISE_DPS = np.array([6.0, 9.7, 10.9])
# Pedal -> acceleration (m/s^2) one step later, by speed: medians of the v15 teacher drives
# (pure action pedals, pedal held 2 steps; 2026-12-18). In-between pedals (the smoother's
# duty cycles) interpolate between the columns.
ACC_SPEEDS_MPS = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 16.0])
ACC_PEDALS = np.array([-0.35, 0.0, 0.35, 0.65])
ACC_TABLE = np.array([
    [-5.0, -18.0, -20.0, -20.0, -21.0, -21.0, -21.0, -21.0],    # brake
    [-5.9, -6.7, -7.3, -7.2, -7.2, -7.3, -7.2, -4.0],           # coast
    [0.8, 2.4, 2.7, 2.5, 1.5, 1.0, 1.0, 0.4],                   # gentle 0.35
    [6.2, 10.4, 10.4, 10.9, 8.6, 6.9, 5.9, 4.0],                # cruise 0.65
])


def pedal_accel(pedal: float, speed: float) -> float:
    col = [float(np.interp(speed, ACC_SPEEDS_MPS, row)) for row in ACC_TABLE]
    return float(np.interp(pedal, ACC_PEDALS, col))
MAX_SPEED_MPS = 30.0
STEP_S = 0.084                      # median step time in the game
NO_REVERSE_SPEED_MPS = 1.0          # env.NO_REVERSE_SPEED_MPS: brake at a standstill = coast

CAR_LENGTH_M, CAR_WIDTH_M = 4.8, 2.0
HALF_TRACK_M = 0.85                 # centre to the outer wheels
PED_SIZE_M = 0.6
# Off the road: both wheels of one side past the kerb (the game's wheel surface check: two
# wheels on the pavement). The map's road edges are only roughly where the kerbs are: in
# 804 game off-road endings (reports/logs, 2026-12-18) the outer wheel was a median 0.15 m
# INSIDE the map edge when the pavement check fired, p10 0.9 m outside, p90 0.75 m inside.
# Each road link gets its own kerb shift (+ = kerb further out than the map edge) drawn
# from that spread, plus a small per-episode bias (CarParams.kerb_shift_m).
WHEELS_PAST_EDGE_M = 0.0
KERB_SHIFT_U = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
KERB_SHIFT_M = np.array([-1.2, -0.75, -0.45, -0.15, 0.35, 0.92, 1.5])
STUCK_S = 15.0

# GTA SA traffic lights (CTrafficLights, Vice City timing at half speed): a 32.768 s cycle.
LIGHT_CYCLE_S = 32.768
# The game's clock runs 1.5x the wall clock that steps, speeds and waits are measured in:
# 1480 complete phases in the game recordings last 6.7 s green, 1.35 s amber, 13.8 s red
# (2026-12-22). Before, simulated reds lasted 21 s.
LIGHT_CLOCK_RATE = 1.5


def light_phase_at(t_s: float, group: int) -> int:
    """0 green, 1 amber, 2 red for signal group 1 or 2 at wall-clock time ``t_s``."""
    p = t_s * LIGHT_CLOCK_RATE % LIGHT_CYCLE_S
    if group == 1:
        return 0 if p < 10.0 else 1 if p < 12.0 else 2
    return 2 if p < 12.0 else 0 if p < 22.0 else 1 if p < 24.0 else 2


@dataclass
class CarParams:
    """One episode's car / world parameters (randomised around the measured values)."""

    extra_delay: int = 0               # steps of steering delay on top of the fitted response
    steer_gain: float = 1.0
    accel_gain: float = 1.0
    brake_gain: float = 1.0
    dt_s: float = STEP_S
    dt_jitter_s: float = 0.008
    kerb_shift_m: float = 0.0          # + = the real kerb is further out than the map edge
    # Lidar world, two layers along every road edge (fitted to the game's ray statistics,
    # 2026-12-18: the 40 m band sees something ~65% of the time at every angle, the 12 m band
    # 20-30% to the right and 2-5% to the left): kerbside clutter (parked cars, fences,
    # hedges, poles) close to the kerb, sparse; buildings / trees further back, dense.
    near_offset_m: float = 1.5
    near_density: float = 0.3
    far_offset_m: float = 9.0
    far_density: float = 0.75
    ray_fail_p: float = 0.002
    noise_scale: float = 1.0           # detector error scale
    yaw_noise: float = 1.0             # x YAW_NOISE_DPS

    @classmethod
    def randomized(cls, rng: np.random.Generator) -> "CarParams":
        return cls(
            extra_delay=int(rng.choice([0, 0, 0, 1])),
            steer_gain=float(rng.uniform(0.85, 1.15)),
            accel_gain=float(rng.uniform(0.8, 1.2)),
            brake_gain=float(rng.uniform(0.8, 1.2)),
            dt_s=float(rng.uniform(0.08, 0.115)),     # game step 0.083 (2026-12-18), 0.10-0.12 with lidar distances + CPU load
            dt_jitter_s=float(rng.uniform(0.005, 0.025)),
            kerb_shift_m=float(rng.uniform(-0.2, 0.2)),
            near_offset_m=float(rng.uniform(0.3, 4.0)),
            near_density=float(rng.uniform(0.15, 0.45)),
            far_offset_m=float(rng.uniform(4.0, 20.0)),
            far_density=float(rng.uniform(0.45, 0.85)),
            ray_fail_p=float(rng.uniform(0.0, 0.01)),
            noise_scale=float(rng.uniform(0.9, 1.3)),
            yaw_noise=float(rng.uniform(0.8, 1.2)),
        )


# Open-loop replay (2026-12-19) of the game's recorded steering through this model, starting
# from the recorded yaw and speed: heading change over 15 steps tracks the game (r 0.96 on the
# policy's drives) but 25-30% too small (errors-in-variables shrink in the ARX fit). x1.3
# matches the policy's drives (slope 0.95) and the teacher's within 13%.
STEER_RESPONSE = 1.3
# Below 4 m/s the lock tables (measured from 3.5 m/s up) turned the car 2-5x faster than the
# game (2026-12-19, median yaw at full lock held 4+ steps: game 1.9 / 15 / 30 / 45 deg/s at
# 0.3-1 / 1-2 / 2-3 / 3-4 m/s, sim 9.7 / 32 / 52 / 53): creeping up to a light, the policy's
# steering spun the car out of its lane.
LOW_SPEED_MPS = np.array([0.65, 1.5, 2.5, 3.5, 5.0])
LOW_SPEED_FACTOR = np.array([0.2, 0.48, 0.58, 0.84, 1.0])


def yaw_rate_for(steer: float, speed: float) -> float:
    """Steady turning rate (deg/s, + = left) of a steering command (+ = right)."""
    if steer == 0.0 or speed < 0.3:
        return 0.0
    table = FULL_LOCK_DPS if abs(steer) > 0.75 else HALF_LOCK_DPS
    return -math.copysign(float(np.interp(speed, YAW_SPEEDS_MPS, table)) * min(1.0, speed / 2.0)
                          * float(np.interp(speed, LOW_SPEED_MPS, LOW_SPEED_FACTOR)), steer)


@dataclass
class SimCar:
    """The player car: position, heading (rad, 0 = +y, + = counter-clockwise), speed, yaw."""

    x: float
    y: float
    h: float
    v: float = 0.0
    yaw_dps: float = 0.0
    prev_yaw_dps: float = 0.0
    u_hist: list = field(default_factory=lambda: [0.0] * 6)     # u[i], u[i-1], ...
    prev_pedal: float = 0.0

    @property
    def forward(self) -> tuple[float, float]:
        return -math.sin(self.h), math.cos(self.h)

    def step(self, pedal: float, steer: float, dt: float, p: CarParams,
             rng: Optional[np.random.Generator] = None) -> None:
        self.u_hist = [yaw_rate_for(steer, self.v) * STEER_RESPONSE * p.steer_gain] + self.u_hist[:-1]
        a1 = float(np.interp(self.v, ARX_SPEEDS_MPS, ARX_A[:, 0]))
        a2 = float(np.interp(self.v, ARX_SPEEDS_MPS, ARX_A[:, 1]))
        u = self.u_hist[p.extra_delay:p.extra_delay + ARX_B.shape[1]]
        drive = sum(float(np.interp(self.v, ARX_SPEEDS_MPS, ARX_B[:, k])) * u[k] for k in range(len(u)))
        yaw = a1 * self.yaw_dps + a2 * self.prev_yaw_dps + drive
        if rng is not None and p.yaw_noise > 0:
            ref = float(np.interp(self.v, YAW_SPEEDS_MPS, HALF_LOCK_DPS)) or 1.0
            steering = min(1.0, max(abs(x) for x in self.u_hist[:4]) / ref)
            if steering > 0:
                yaw += float(rng.normal(0.0, steering * p.yaw_noise * np.interp(self.v, ARX_SPEEDS_MPS, YAW_NOISE_DPS)))
        if self.v < 0.3:
            yaw = 0.0
        self.prev_yaw_dps, self.yaw_dps = self.yaw_dps, yaw
        a = pedal_accel(self.prev_pedal, self.v)
        self.prev_pedal = pedal
        if a > 0:
            a *= p.accel_gain
        else:
            a *= p.brake_gain
        self.v = min(MAX_SPEED_MPS, max(0.0, self.v + a * dt))
        self.h += math.radians(self.yaw_dps) * dt
        fx, fy = self.forward
        self.x += fx * self.v * dt
        self.y += fy * self.v * dt


def to_local(x: float, y: float, cx: float, cy: float, fx: float, fy: float) -> tuple[float, float]:
    """(front, left) of a world point from a car at (cx, cy) heading (fx, fy)."""
    dx, dy = x - cx, y - cy
    return dx * fx + dy * fy, dx * -fy + dy * fx


def box_segments(x: float, y: float, fx: float, fy: float, length: float, width: float) -> np.ndarray:
    """The 4 sides of an oriented box as (4, 4) x0, y0, x1, y1."""
    lx, ly = -fy, fx
    hl, hw = length / 2.0, width / 2.0
    c = [(x + fx * a + lx * b, y + fy * a + ly * b) for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
    return np.array([(*c[i], *c[(i + 1) % 4]) for i in range(4)], dtype=np.float64)


# ------------------------------------------------------------------ walls / lidar
class WallMap:
    """Walls along the road edges, built per road link on first use.

    Each link gets wall pieces (PIECE_M long) along both road edges; at ray time they are
    pushed out by the episode's pavement width and thinned to its wall density. A piece
    that would stand inside another road (junctions, merging roads, the inside of bends)
    is dropped.
    """

    PIECE_M = 4.0
    FILTER_SIDEWALK_M = 3.0
    GAP_HALF_WIDTH_M = 4.5          # road links with no navi record (map gaps): assumed width
    GRID_M = 50.0

    def __init__(self, road_map: NaviMap, graph=None):
        self.rm = road_map
        rows = []
        for link in road_map.links:
            dn = math.hypot(link.dir_x, link.dir_y) or 1.0
            tx, ty = link.dir_x / dn, link.dir_y / dn
            pos = NaviMap._position(link, link.x, link.y, tx, ty)
            sa = tx * (link.ax - link.x) + ty * (link.ay - link.y)
            sb = tx * (link.bx - link.x) + ty * (link.by - link.y)
            rows.append((link.x, link.y, tx, ty, min(sa, sb), max(sa, sb), pos.right_edge_m, pos.left_edge_m))
        if graph is not None:
            rows.extend(self._gap_links(road_map, graph))
        a = np.array(rows, dtype=np.float64).reshape(-1, 8)
        self.cx, self.cy, self.tx, self.ty, self.s0, self.s1, self.right, self.left = a.T.copy()
        self._grid: dict[tuple[int, int], list[int]] = {}
        for i in range(len(a)):
            ends = [(self.cx[i] + self.tx[i] * s, self.cy[i] + self.ty[i] * s) for s in (self.s0[i], self.s1[i])]
            xs, ys = [e[0] for e in ends], [e[1] for e in ends]
            for gx in range(int(min(xs) // self.GRID_M), int(max(xs) // self.GRID_M) + 1):
                for gy in range(int(min(ys) // self.GRID_M), int(max(ys) // self.GRID_M) + 1):
                    self._grid.setdefault((gx, gy), []).append(i)
        self._pieces: dict[int, np.ndarray] = {}
        self._local_key = None
        self._local = np.zeros((0, 7))

    @classmethod
    def _gap_links(cls, road_map: NaviMap, graph) -> list[tuple]:
        """Car road links of the path-node graph that NaviMap dropped (no navi record)."""
        have = set()
        for link in road_map.links:
            a, b = (round(link.ax * 2), round(link.ay * 2)), (round(link.bx * 2), round(link.by * 2))
            have.add((a, b))
            have.add((b, a))
        rows, w = [], cls.GAP_HALF_WIDTH_M
        for area in graph.areas.values():
            for node in area.nodes[:area.vehicle_count]:
                for target in area.links_of(node):
                    if target.node >= graph.areas.get(target.area, area).vehicle_count:
                        continue
                    other = graph.node_by_identity(target.area, target.node)
                    if other is None or (target.area, target.node) < (node.area, node.index):
                        continue
                    key = ((round(node.x * 2), round(node.y * 2)), (round(other.x * 2), round(other.y * 2)))
                    length = math.hypot(other.x - node.x, other.y - node.y)
                    if key in have or length < 0.5:
                        continue
                    tx, ty = (other.x - node.x) / length, (other.y - node.y) / length
                    rows.append(((node.x + other.x) / 2, (node.y + other.y) / 2, tx, ty,
                                 -length / 2, length / 2, -w, w))
        return rows

    def _links_near(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        g = self.GRID_M
        found: set[int] = set()
        for gx in range(int(x0 // g), int(x1 // g) + 1):
            for gy in range(int(y0 // g), int(y1 // g) + 1):
                found.update(self._grid.get((gx, gy), ()))
        return np.fromiter(found, dtype=np.int64, count=len(found))

    def pieces(self, i: int) -> np.ndarray:
        """(k, 7): x0, y0, x1, y1, outward normal x, y, piece id."""
        got = self._pieces.get(i)
        if got is not None:
            return got
        length = self.s1[i] - self.s0[i]
        k = max(1, int(math.ceil(length / self.PIECE_M)))
        edges = np.linspace(self.s0[i], self.s1[i], k + 1)
        tx, ty, nx, ny = self.tx[i], self.ty[i], -self.ty[i], self.tx[i]     # n = left normal
        rows = []
        for side, lat in ((-1.0, self.right[i]), (1.0, self.left[i])):
            a, b = edges[:-1], edges[1:]
            x0 = self.cx[i] + tx * a + nx * lat
            y0 = self.cy[i] + ty * a + ny * lat
            x1 = self.cx[i] + tx * b + nx * lat
            y1 = self.cy[i] + ty * b + ny * lat
            ox, oy = np.full(k, side * nx), np.full(k, side * ny)
            rows.append(np.stack([x0, y0, x1, y1, ox, oy], axis=1))
        p = np.concatenate(rows)
        mx = (p[:, 0] + p[:, 2]) / 2 + p[:, 4] * self.FILTER_SIDEWALK_M
        my = (p[:, 1] + p[:, 3]) / 2 + p[:, 5] * self.FILTER_SIDEWALK_M
        near = self._links_near(mx.min() - 30, my.min() - 30, mx.max() + 30, my.max() + 30)
        if len(near):
            dx = mx[:, None] - self.cx[near][None, :]
            dy = my[:, None] - self.cy[near][None, :]
            s = dx * self.tx[near] + dy * self.ty[near]
            lat = dx * -self.ty[near] + dy * self.tx[near]
            inside = ((s > self.s0[near] - 1.0) & (s < self.s1[near] + 1.0)
                      & (lat > self.right[near] - 0.5) & (lat < self.left[near] + 0.5))
            p = p[~inside.any(axis=1)]
        ids = i * 1000 + np.arange(len(p), dtype=np.float64)
        p = np.concatenate([p, ids[:, None]], axis=1)
        self._pieces[i] = p
        return p

    def kerb_shift(self, idx: np.ndarray, seed: int) -> np.ndarray:
        """Per-link kerb shift for this episode (hash of link index and seed -> KERB_SHIFT spread)."""
        h = (idx.astype(np.uint64) * np.uint64(40503) + np.uint64(seed * 7919 + 1)) * np.uint64(2654435761)
        u = (h % np.uint64(1 << 32)).astype(np.float64) / float(1 << 32)
        return np.interp(u, KERB_SHIFT_U, KERB_SHIFT_M)

    def road_offset(self, idx: np.ndarray, seed: int) -> np.ndarray:
        """Per-link sideways offset (m, + = left) of the real road from the map's lane: the
        camera and both kerbs follow it (Box-Muller of two hashes of link index and seed)."""
        idx = np.asarray(idx).astype(np.uint64)
        h1 = (idx * np.uint64(69069) + np.uint64(seed * 3571 + 5)) * np.uint64(2654435761)
        h2 = (idx * np.uint64(1103515245) + np.uint64(seed * 1597 + 11)) * np.uint64(2246822519)
        u1 = ((h1 % np.uint64(1 << 32)).astype(np.float64) + 0.5) / float(1 << 32)
        u2 = (h2 % np.uint64(1 << 32)).astype(np.float64) / float(1 << 32)
        return ROAD_OFFSET_STD_M * np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

    def on_road(self, xs: np.ndarray, ys: np.ndarray, shift: float = 0.0, seed: Optional[int] = None) -> np.ndarray:
        """Which points lie on some road's carriageway (its edges moved out by ``shift``, and
        by each link's own kerb shift when ``seed`` is given): the wheel-surface check."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        near = self._links_near(xs.min() - 30, ys.min() - 30, xs.max() + 30, ys.max() + 30)
        if not len(near):
            return np.zeros(len(xs), dtype=bool)
        dx = xs[:, None] - self.cx[near][None, :]
        dy = ys[:, None] - self.cy[near][None, :]
        s = dx * self.tx[near] + dy * self.ty[near]
        lat = dx * -self.ty[near] + dy * self.tx[near]
        out = shift + (KERB_WIDTH_SHARE * self.kerb_shift(near, seed) if seed is not None else 0.0)
        off = self.road_offset(near, seed) if seed is not None else 0.0
        inside = ((s > self.s0[near] - 1.0) & (s < self.s1[near] + 1.0)
                  & (lat > self.right[near] - out + off) & (lat < self.left[near] + out + off))
        return inside.any(axis=1)

    def local(self, x: float, y: float, radius: float = 70.0) -> np.ndarray:
        key = (round(x / 20.0), round(y / 20.0))
        if key != self._local_key:
            near = self._links_near(x - radius, y - radius, x + radius, y + radius)
            parts = [self.pieces(int(i)) for i in near]
            self._local = np.concatenate(parts) if parts else np.zeros((0, 7))
            self._local_key = key
        return self._local


NEAR_LEFT_KEEP = 0.15
RAY_DIST_BINS = 8.0     # gtasa_perception.js RAY_DIST_STEPS = 3 (2026-12-19; was 4 -> 16)
# The real road is not where the map's lane says (2026-12-19): 60% of the lane camera's
# "error" against the map is fixed by place (drives over the same 15 m agree, r 0.51), i.e. the
# camera tracks the real road and the policy follows it. Without this the simulated camera
# led the car into kerbs it could not see. 0.17 camera units by place / slope 0.36 -> ~0.85 m,
# part of it visual bias of the detector, so 0.5 m; the off-road events' spread (0.65 m around
# the map edge) is then shared with a smaller symmetric widening.
ROAD_OFFSET_STD_M = 0.5
KERB_WIDTH_SHARE = 0.6
# The lane camera's per-drive offset varies 0.075-0.095 between the policy's game drives
# (straight road, rounds 7-14); the teacher recordings say 0.15 (noisy-teacher drives), and
# with that the game's best policy left the road in 2/3 of simulated tests (2026-12-19).
LANE_OFFSET_SPREAD_MAX = 0.06     # what place does not explain


def present_mask(ids: np.ndarray, seed: int, density: float) -> np.ndarray:
    """Which wall pieces stand this episode (hash of piece id and episode seed)."""
    h = (ids.astype(np.uint64) * np.uint64(2654435761) + np.uint64(seed * 97 + 13)) % np.uint64(1 << 32)
    return (h.astype(np.float64) / float(1 << 32)) < density


def cast_rays(cx: float, cy: float, fx: float, fy: float, segs: np.ndarray,
              rng: np.random.Generator, fail_p: float) -> tuple[tuple, tuple]:
    """(rays, ray_dist) like bridge/gtasa_perception.js castFan: per angle and band 1.0 clear /
    0.0 blocked, and the hit as a fraction of the band's range, bisected in 4 steps."""
    rays, dists = [], []
    lx, ly = fx, fy
    for angle in RAY_ANGLES_DEG:
        rel = math.radians(angle)                  # + = to the right
        dx = math.sin(rel) * -(-fy) + math.cos(rel) * fx      # right vector = (fy, -fx)
        dy = math.sin(rel) * -fx + math.cos(rel) * fy
        row, drow = [], []
        for rng_m, _height, start in RAY_PROBES:
            px, py = cx + lx * start, cy + ly * start
            ex, ey = dx * rng_m, dy * rng_m
            t = 1.0
            if len(segs):
                qx, qy = segs[:, 0], segs[:, 1]
                sx, sy = segs[:, 2] - qx, segs[:, 3] - qy
                den = ex * sy - ey * sx
                ok = np.abs(den) > 1e-9
                den = np.where(ok, den, 1.0)
                wx, wy = qx - px, qy - py
                tt = (wx * sy - wy * sx) / den
                uu = (wx * ey - wy * ex) / den
                hit = ok & (tt >= 0.0) & (tt <= 1.0) & (uu >= 0.0) & (uu <= 1.0)
                if hit.any():
                    t = float(tt[hit].min())
            if angle == 180.0:
                # The rear ray starts ahead of the car and runs back through it: in the game the
                # 12 m band is always blocked, the 40 m band 92% of the time (round-7 drives).
                t = min(t, max(0.0, start - CAR_LENGTH_M / 2) / rng_m) if (rng_m < 20.0 or rng.random() < 0.92) else t
            if rng.random() < fail_p:
                row.append(0.5)
                drow.append(-1.0)
            elif t >= 1.0:
                row.append(1.0)
                drow.append(1.0)
            else:
                row.append(0.0)
                drow.append(round((math.floor(t * RAY_DIST_BINS) + 0.5) / RAY_DIST_BINS, 3))
        rays.append(tuple(row))
        dists.append(tuple(drow))
    return tuple(rays), tuple(dists)


def cast_front_fan(cx: float, cy: float, fx: float, fy: float, segs: np.ndarray,
                   rng: np.random.Generator, fail_p: float) -> list[float]:
    """``front_fan`` like bridge/gtasa_perception.js castFrontFan (see lidar_gap.py)."""
    out, px, py = [], cx + fx * FAN_START_M, cy + fy * FAN_START_M
    bins = 2.0 ** FAN_STEPS
    for angle in FAN_ANGLES_DEG:
        a, t = math.radians(angle), 1.0
        ex = (math.sin(a) * fy + math.cos(a) * fx) * FAN_RANGE_M      # right vector = (fy, -fx)
        ey = (-math.sin(a) * fx + math.cos(a) * fy) * FAN_RANGE_M
        if len(segs):
            qx, qy = segs[:, 0], segs[:, 1]
            sx, sy = segs[:, 2] - qx, segs[:, 3] - qy
            den = ex * sy - ey * sx
            ok = np.abs(den) > 1e-9
            den = np.where(ok, den, 1.0)
            wx, wy = qx - px, qy - py
            tt, uu = (wx * sy - wy * sx) / den, (wx * ey - wy * ex) / den
            hit = ok & (tt >= 0.0) & (tt < 1.0) & (uu >= 0.0) & (uu <= 1.0)
            if hit.any():
                t = float(tt[hit].min())
        out.append(-1.0 if rng.random() < fail_p else FAN_RANGE_M if t >= 1.0
                   else (math.floor(t * bins) + 0.5) / bins * FAN_RANGE_M)
    return out


# ------------------------------------------------------------------ detectors
LIGHT_DIST_EDGES = (0.0, 8.0, 16.0, 25.0, 35.0, 45.0, 60.0, 80.0)
LIGHT_CLASSES = ("none", "red", "amber", "green")
PHASE_TO_CLASS = {2: 1, 1: 2, 0: 3}           # game phase (0 green, 1 amber, 2 red) -> class index
LANE_TURN_SPLIT_DEG = 25.0


def light_bin(cls: int, dist_m: float) -> str:
    if cls == 0:
        return "none"
    b = int(np.searchsorted(LIGHT_DIST_EDGES, dist_m, side="right")) - 1
    return f"{LIGHT_CLASSES[cls]}_{min(max(b, 0), len(LIGHT_DIST_EDGES) - 2)}"


class SimCalibration:
    """Recorded detector outputs by situation (tools/sim_calibrate.py), or a plain noise model."""

    def __init__(self, light: dict[str, np.ndarray], lane: dict[str, np.ndarray],
                 lane_gain: np.ndarray, lane_bias: np.ndarray, source: str,
                 lane_edges: Optional[list] = None, lane_cond: Optional[dict] = None):
        self.light, self.lane, self.lane_gain, self.lane_bias, self.source = light, lane, lane_gain, lane_bias, source
        # per output: truth-quantile bin edges and the detector's outputs in each bin
        self.lane_edges, self.lane_cond = lane_edges, lane_cond
        # per output: (truth bin centres, detector median, detector spread) and the error's
        # timing (weight, fast AR coefficient, slow AR coefficient); see tools/sim_calibrate.py
        self.lane_curve: Optional[list] = None
        # per output, per-drive model: slope, offset mean, offset spread across drives, error
        # std within a drive, error timing (weight, fast AR, slow AR)
        self.lane_drive: Optional[list] = None
        self.lane_ar: Optional[list] = None

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CALIBRATION) -> "SimCalibration":
        path = Path(path)
        if not path.is_file():
            return cls.default()
        d = np.load(path, allow_pickle=False)
        light = {k[len("light__"):]: d[k] for k in d.files if k.startswith("light__")}
        lane = {k[len("lane__"):]: d[k] for k in d.files if k.startswith("lane__")}
        edges = [d[f"lane_edges_{j}"] for j in range(6)] if "lane_edges_0" in d.files else None
        cond = {k[len("lanecond__"):]: d[k] for k in d.files if k.startswith("lanecond__")} if edges else None
        out = cls(light, lane, d["lane_gain"], d["lane_bias"], str(path), edges, cond)
        if "lane_drive_0" in d.files:
            out.lane_drive = [d[f"lane_drive_{j}"] for j in range(6)]
        if "lane_curve_0" in d.files:
            out.lane_curve = [d[f"lane_curve_{j}"] for j in range(6)]
            out.lane_ar = [d[f"lane_ar_{j}"] for j in range(6)]
        return out

    @classmethod
    def default(cls) -> "SimCalibration":
        """No recordings: a detector that is right most of the time with Gaussian errors."""
        rng = np.random.default_rng(0)
        light = {}
        for c in range(4):
            for b in range(len(LIGHT_DIST_EDGES) - 1):
                key = light_bin(c, LIGHT_DIST_EDGES[b] + 0.1)
                n = 400
                p = rng.dirichlet(np.full(4, 0.3), n) * 0.3
                p[:, c] += 0.7
                p /= p.sum(axis=1, keepdims=True)
                d = LIGHT_DIST_EDGES[b + 1]
                res = rng.normal(0.0, 2.0 + 0.12 * d, n) if c else rng.uniform(40, 80, n)
                light[key] = np.concatenate([p, res[:, None]], axis=1).astype(np.float32)
        res = rng.normal(0.0, 0.08, (2000, 6)).astype(np.float32)
        lane = {"straight": res, "turn": res * 2.0}
        return cls(light, lane, np.ones(6, np.float32), np.zeros(6, np.float32), "default")


class _Runs:
    """Draws from a pool in recording order: while the situation stays the same, the next
    recorded row follows (so detector errors keep their timing); a new situation, or now
    and then by chance, jumps to a random row."""

    def __init__(self, rng: np.random.Generator, jump_p: float):
        self.rng, self.jump_p, self.key, self.i = rng, jump_p, None, 0

    def draw(self, key: str, pool: np.ndarray) -> np.ndarray:
        if key != self.key or self.rng.random() < self.jump_p:
            self.key, self.i = key, int(self.rng.integers(len(pool)))
        else:
            self.i = (self.i + 1) % len(pool)
        return pool[self.i]


class SimDetectors:
    def __init__(self, calib: SimCalibration, rng: np.random.Generator):
        self.calib, self.rng = calib, rng
        self.light_runs = _Runs(rng, 0.02)
        self.lane_runs = _Runs(rng, 0.01)
        self.lane_feature_runs = [_Runs(rng, 0.05) for _ in range(6)]
        self.lane_z = np.zeros((6, 2))
        # x the measured lane-camera error (offset spread and error); see SimEnv lane_noise
        self.lane_noise = 1.0
        self.scale = 1.0

    def reset(self, scale: float) -> None:
        self.light_runs.key = self.lane_runs.key = None
        for r in self.lane_feature_runs:
            r.key = None
        self.lane_z = self.rng.normal(size=(6, 2))
        self.scale = scale
        drive = self.calib.lane_drive
        k = self.lane_noise
        self.lane_offset = (np.array([d[1] + min(float(d[2]), LANE_OFFSET_SPREAD_MAX) * self.rng.normal() * scale * k
                                      for d in drive])
                            if drive is not None else np.zeros(6))

    def light(self, cls: int, dist_m: float):
        """(probs over none/red/amber/green or None, distance estimate m)."""
        key = light_bin(cls, dist_m)
        pool = self.calib.light.get(key)
        if pool is None or not len(pool):
            # nearest distance bin of the same class with data
            for b in range(len(LIGHT_DIST_EDGES) - 2, -1, -1):
                alt = f"{LIGHT_CLASSES[cls]}_{b}"
                if alt in self.calib.light and len(self.calib.light[alt]):
                    key, pool = alt, self.calib.light[alt]
                    break
            else:
                key, pool = "none", self.calib.light["none"]
        row = self.light_runs.draw(key, pool)
        probs = row[:4]
        if not np.all(np.isfinite(probs)):
            return None, float("nan")
        est = float(row[4])
        if cls and key != "none":
            est = dist_m + est * self.scale
        return np.asarray(probs, dtype=np.float32), est

    def lane(self, truth: np.ndarray, turn_ahead_deg: float) -> Optional[np.ndarray]:
        c = self.calib
        if c.lane_drive is not None:
            out = np.empty(len(truth), np.float32)
            for j, x in enumerate(truth):
                slope, _, _, err_std, w, f1, f2 = (float(v) for v in c.lane_drive[j])
                z = self.lane_z[j]
                z[0] = f1 * z[0] + math.sqrt(1 - f1 * f1) * self.rng.normal()
                z[1] = f2 * z[1] + math.sqrt(1 - f2 * f2) * self.rng.normal()
                e = math.sqrt(w) * z[0] + math.sqrt(1 - w) * z[1]
                out[j] = slope * x + self.lane_offset[j] + err_std * e * self.scale * self.lane_noise
            return np.clip(out, -1.0, 1.0)
        if c.lane_curve is not None:
            out = np.empty(len(truth), np.float32)
            for j, x in enumerate(truth):
                centre, med, std = c.lane_curve[j]
                w, f1, f2 = (float(v) for v in c.lane_ar[j])
                z = self.lane_z[j]
                z[0] = f1 * z[0] + math.sqrt(1 - f1 * f1) * self.rng.normal()
                z[1] = f2 * z[1] + math.sqrt(1 - f2 * f2) * self.rng.normal()
                e = math.sqrt(w) * z[0] + math.sqrt(1 - w) * z[1]
                out[j] = float(np.interp(x, centre, med)) + float(np.interp(x, centre, std)) * e * self.scale
            return np.clip(out, -1.0, 1.0)
        if c.lane_edges is not None:
            out = np.empty(len(truth), np.float32)
            for j, x in enumerate(truth):
                edges = c.lane_edges[j]
                k = int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2))
                pool = c.lane_cond.get(f"{j}_{k}")
                if pool is None or not len(pool):
                    out[j] = c.lane_gain[j] * x + c.lane_bias[j]
                    continue
                v = float(self.lane_feature_runs[j].draw(f"{k}", pool))
                # the detector's spread around what it says for this truth, scaled per episode
                centre = float(np.median(pool))
                out[j] = centre + (v - centre) * self.scale
            return np.clip(out, -1.0, 1.0)
        key = "turn" if abs(turn_ahead_deg) > LANE_TURN_SPLIT_DEG else "straight"
        row = self.lane_runs.draw(key, self.calib.lane[key])
        if not np.all(np.isfinite(row)):
            return None
        return np.clip(self.calib.lane_gain * truth + self.calib.lane_bias + row * self.scale, -1.0, 1.0)


# ------------------------------------------------------------------ traffic
def boxes_overlap(ax: float, ay: float, afx: float, afy: float, bx: float, by: float, bfx: float, bfy: float,
                  length: float, width: float) -> bool:
    """Two equal oriented rectangles (centre, unit forward) overlap (separating axis test)."""
    dx, dy = bx - ax, by - ay
    hl, hw = length / 2, width / 2
    axes = ((afx, afy), (-afy, afx), (bfx, bfy), (-bfy, bfx))
    for ux, uy in axes:
        ra = hl * abs(afx * ux + afy * uy) + hw * abs(-afy * ux + afx * uy)
        rb = hl * abs(bfx * ux + bfy * uy) + hw * abs(-bfy * ux + bfx * uy)
        if abs(dx * ux + dy * uy) > ra + rb:
            return False
    return True


@dataclass
class TrafficCar:
    x: float
    y: float
    fx: float
    fy: float
    v: float
    target_v: float
    lane_left: float
    link: object = None
    dead: bool = False


@dataclass
class Pedestrian:
    x: float
    y: float
    vx: float
    vy: float
    cross_at_m: float = -1.0           # starts crossing when the player is this close (-1 = never)
    cross_vx: float = 0.0
    cross_vy: float = 0.0
    crossing: bool = False
    cross_left_m: float = 0.0          # metres still to walk across
    dead: bool = False


class Traffic:
    """Cars following the lanes (straightest way on, stopping at red lights, behind the car
    ahead and at road ends) and pedestrians on the pavements, some crossing the road."""

    FOLLOW_GAP_M = 7.0
    LOOK_M = 45.0
    YIELD_M = 10.0
    YIELD_HALF_M = 3.2
    PED_KEEP_M = 1.0           # a pedestrian stops rather than walk closer than this to a car's side
    DESPAWN_M = 170.0

    def __init__(self, road_map: NaviMap, rng: np.random.Generator, n_cars: int, n_peds: int):
        self.rm, self.rng, self.n_cars, self.n_peds = road_map, rng, n_cars, n_peds
        self.cars: list[TrafficCar] = []
        self.peds: list[Pedestrian] = []

    def reset(self, ego: SimCar, ego_lane, ego_target: float, n_cars: int, n_peds: int) -> None:
        self.cars, self.peds = [], []
        self.n_cars, self.n_peds = n_cars, n_peds
        for _ in range(n_cars * 3):
            if len(self.cars) >= n_cars:
                break
            self._spawn_car(ego, ego_lane, ego_target, initial=True)
        for _ in range(n_peds * 3):
            if len(self.peds) >= n_peds:
                break
            self._spawn_ped(ego, ego_lane, initial=True)

    # -- spawning
    def _free(self, x: float, y: float, ego: SimCar, min_m: float = 9.0) -> bool:
        if math.hypot(x - ego.x, y - ego.y) < min_m:
            return False
        return all(math.hypot(x - c.x, y - c.y) > min_m for c in self.cars)

    def _path_point(self, ego: SimCar, lane, dist: float, lateral: float) -> tuple[float, float, float, float]:
        """World point ``dist`` along the player's road and its travel direction there."""
        x0, y0 = self.rm.lane_point_ahead(lane, ego.x, ego.y, dist, lateral)
        x1, y1 = self.rm.lane_point_ahead(lane, ego.x, ego.y, dist + 2.0, lateral)
        n = math.hypot(x1 - x0, y1 - y0) or 1.0
        return x0, y0, (x1 - x0) / n, (y1 - y0) / n

    def _spawn_car(self, ego: SimCar, lane, target: float, initial: bool = False) -> None:
        r = self.rng.random()
        if lane is not None and r < 0.45:            # ahead of us, our direction
            d = float(self.rng.uniform(15.0 if initial else 60.0, 110.0))
            x, y, fx, fy = self._path_point(ego, lane, d, target)
        elif lane is not None and r < 0.75 and lane.two_way:   # oncoming
            d = float(self.rng.uniform(25.0, 140.0))
            x, y, fx, fy = self._path_point(ego, lane, d, -target)
            fx, fy = -fx, -fy
        else:                                        # anywhere around
            ang = self.rng.uniform(0, 2 * math.pi)
            dist = self.rng.uniform(40.0, 140.0)
            px, py = ego.x + math.cos(ang) * dist, ego.y + math.sin(ang) * dist
            near = self.rm.locate(px, py, 1.0, 0.0, max_metres=20.0)
            if near is None:
                return
            link = near.link
            dn = math.hypot(link.dir_x, link.dir_y) or 1.0
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            fx, fy = sign * link.dir_x / dn, sign * link.dir_y / dn
            x, y = link.x, link.y
        at = self.rm.locate(x, y, fx, fy, max_metres=6.0)
        if at is None or not at.lane_centres or at.wrong_way:
            return
        left = min(at.lane_centres, key=lambda c: abs(c - at.left_m))
        # put it on its lane centre
        x, y = x + -at.travel_y * (left - at.left_m), y + at.travel_x * (left - at.left_m)
        if not self._free(x, y, ego, 9.0 if initial else 30.0):
            return
        v0 = float(self.rng.uniform(0.0, 12.0))
        self.cars.append(TrafficCar(x, y, at.travel_x, at.travel_y, v0, float(self.rng.uniform(8.0, 15.0)),
                                    left, at.link))

    def _spawn_ped(self, ego: SimCar, lane, initial: bool = False) -> None:
        if lane is None:
            return
        d = float(self.rng.uniform(10.0 if initial else 45.0, 90.0))
        side = -1.0 if self.rng.random() < 0.6 else 1.0
        edge = lane.right_edge_m if side < 0 else lane.left_edge_m
        lateral = edge + side * float(self.rng.uniform(0.6, 2.5))
        x, y, tx, ty = self._path_point(ego, lane, d, lateral)
        speed = float(self.rng.uniform(1.0, 1.7))
        direction = 1.0 if self.rng.random() < 0.5 else -1.0
        ped = Pedestrian(x, y, tx * speed * direction, ty * speed * direction)
        if self.rng.random() < 0.3:                   # will cross the road in front of us
            ped.cross_at_m = float(self.rng.uniform(12.0, 45.0))
            nx, ny = -ty, tx                          # left normal of the road
            s = float(self.rng.uniform(1.1, 1.7))
            ped.cross_vx, ped.cross_vy = -side * nx * s, -side * ny * s
            ped.cross_left_m = (lane.left_edge_m - lane.right_edge_m) + 2.0 * abs(lateral - edge) + 1.0
        self.peds.append(ped)

    # -- stepping
    def _leader_gap(self, car: TrafficCar, ego: SimCar) -> tuple[float, float]:
        best, speed = math.inf, 0.0
        for other in self.cars:
            if other is car:
                continue
            f, l = to_local(other.x, other.y, car.x, car.y, car.fx, car.fy)
            if 0.0 < f < self.LOOK_M and abs(l) < 1.8 and f < best:
                best, speed = f, other.v
        f, l = to_local(ego.x, ego.y, car.x, car.y, car.fx, car.fy)
        if 0.0 < f < self.LOOK_M and abs(l) < 1.8 and f < best:
            best, speed = f, ego.v
        # 2026-12-21: cars crossing or turning at a junction drove into the player (their
        # follow rule only saw their own lane). Like the game's NPC drivers, give way to the
        # player anywhere just in front of them.
        if 0.0 < f < self.YIELD_M + car.v and abs(l) < self.YIELD_HALF_M and f < best:
            best, speed = f, 0.0
        for ped in self.peds:
            f, l = to_local(ped.x, ped.y, car.x, car.y, car.fx, car.fy)
            if 0.0 < f < 20.0 and abs(l) < 1.6 and f - 1.0 < best:
                best, speed = f + self.FOLLOW_GAP_M - 4.0, 0.0
        return best, speed

    def step(self, dt: float, ego: SimCar, ego_lane, ego_target: float, phase_of) -> None:
        from .teacher_drive import light_cap
        for car in self.cars:
            lane = self.rm.locate(car.x, car.y, car.fx, car.fy, prefer=car.link)
            if lane is None or lane.wrong_way or not lane.lane_centres:
                car.dead = True
                continue
            if lane.link is not car.link:
                car.link = lane.link
                car.lane_left = min(lane.lane_centres, key=lambda c: abs(c - lane.left_m))
            ahead = max(6.0, car.v * 0.8)
            ax, ay = self.rm.lane_point_ahead(lane, car.x, car.y, ahead, car.lane_left)
            cap = car.target_v
            reach = self.rm._last_reach_m
            if reach < ahead - 0.5:
                cap = min(cap, math.sqrt(2.0 * 3.0 * max(0.0, self.rm.road_ahead_m(lane, car.x, car.y, 40.0) - 5.0)))
                if car.v < 0.2:
                    car.dead = True
                    continue
            light = self.rm.light_ahead(lane, car.x, car.y, 60.0)
            if light is not None:
                cap = min(cap, light_cap(phase_of(light[0]), light[1] - 3.0, car.v))
            gap, lead_v = self._leader_gap(car, ego)
            if gap < math.inf:
                room = gap - self.FOLLOW_GAP_M
                cap = min(cap, 0.0 if room <= 0.3 else lead_v + math.sqrt(2.0 * 3.0 * room))
            a = max(-6.0, min(2.5, (cap - car.v) / 0.5))
            car.v = max(0.0, car.v + a * dt)
            hx, hy = ax - car.x, ay - car.y
            n = math.hypot(hx, hy)
            if n > 0.1:
                want = math.atan2(hy, hx)
                have = math.atan2(car.fy, car.fx)
                turn = (want - have + math.pi) % (2 * math.pi) - math.pi
                limit = math.radians(70.0) * dt
                have += max(-limit, min(limit, turn))
                car.fx, car.fy = math.cos(have), math.sin(have)
            car.x += car.fx * car.v * dt
            car.y += car.fy * car.v * dt
        ex, ey = ego.forward
        for ped in self.peds:
            # 2026-12-21: pedestrians walked into the player's standing car. They wait
            # while their next step would touch it.
            vx, vy = (ped.cross_vx, ped.cross_vy) if ped.crossing else (ped.vx, ped.vy)
            nf, nl = to_local(ped.x + vx * dt * 4, ped.y + vy * dt * 4, ego.x, ego.y, ex, ey)
            if abs(nf) < CAR_LENGTH_M / 2 + self.PED_KEEP_M and abs(nl) < CAR_WIDTH_M / 2 + self.PED_KEEP_M:
                continue
            if ped.cross_at_m > 0 and not ped.crossing and math.hypot(ped.x - ego.x, ped.y - ego.y) < ped.cross_at_m:
                ped.crossing = True
            if ped.crossing and ped.cross_left_m > 0:
                step = math.hypot(ped.cross_vx, ped.cross_vy) * dt
                ped.x += ped.cross_vx * dt
                ped.y += ped.cross_vy * dt
                ped.cross_left_m -= step
                if ped.cross_left_m <= 0:
                    ped.crossing, ped.cross_at_m = False, -1.0
            else:
                ped.x += ped.vx * dt
                ped.y += ped.vy * dt
        fx, fy = ego.forward
        for c in self.cars:
            f, _ = to_local(c.x, c.y, ego.x, ego.y, fx, fy)
            if math.hypot(c.x - ego.x, c.y - ego.y) > self.DESPAWN_M or f < -60.0:
                c.dead = True
        for p in self.peds:
            f, _ = to_local(p.x, p.y, ego.x, ego.y, fx, fy)
            if math.hypot(p.x - ego.x, p.y - ego.y) > 120.0 or f < -30.0:
                p.dead = True
        self.cars = [c for c in self.cars if not c.dead]
        self.peds = [p for p in self.peds if not p.dead]
        if len(self.cars) < self.n_cars and self.rng.random() < 0.3:
            self._spawn_car(ego, ego_lane, ego_target)
        if len(self.peds) < self.n_peds and self.rng.random() < 0.2:
            self._spawn_ped(ego, ego_lane)

    # -- sensing
    def nearest(self, ego: SimCar) -> tuple[Optional[DetectedEntity], Optional[DetectedEntity]]:
        """As bridge/gtasa_perception.js nearestTracked: the closest one ahead in our corridor
        (|left| < 2.5 m), else the closest overall."""
        fx, fy = ego.forward

        def pick(items, speed_of):
            ahead = any_ = None
            for it in items:
                f, l = to_local(it.x, it.y, ego.x, ego.y, fx, fy)
                e = DetectedEntity(range=math.hypot(f, l), front=f, left=l, speed=speed_of(it))
                if f > 0 and abs(l) < 2.5 and (ahead is None or f < ahead.front):
                    ahead = e
                if any_ is None or e.range < any_.range:
                    any_ = e
            return ahead or any_

        return (pick(self.cars, lambda c: c.v) if self.cars else None,
                pick(self.peds, lambda p: math.hypot(p.vx, p.vy)) if self.peds else None)

    def segments(self) -> np.ndarray:
        parts = [box_segments(c.x, c.y, c.fx, c.fy, CAR_LENGTH_M, CAR_WIDTH_M) for c in self.cars]
        for p in self.peds:
            h = PED_SIZE_M / 2
            parts.append(np.array([(p.x - h, p.y, p.x + h, p.y), (p.x, p.y - h, p.x, p.y + h)]))
        return np.concatenate(parts) if parts else np.zeros((0, 4))

    def collision(self, ego: SimCar) -> str:
        fx, fy = ego.forward
        for c in self.cars:
            # oriented boxes (2026-12-21: the old ego-frame test counted a car crossing
            # 1 m in front of the bumper as a hit), shrunk 0.1 m a side for the corners
            if boxes_overlap(ego.x, ego.y, fx, fy, c.x, c.y, c.fx, c.fy,
                             CAR_LENGTH_M - 0.2, CAR_WIDTH_M - 0.2):
                f, _ = to_local(c.x, c.y, ego.x, ego.y, fx, fy)
                if f < 0.0 and ego.v < 1.0:     # run into from behind while standing: not ours
                    c.v = 0.0
                    continue
                return "car"
        for p in self.peds:
            f, l = to_local(p.x, p.y, ego.x, ego.y, fx, fy)
            if abs(f) < CAR_LENGTH_M / 2 + 0.3 and abs(l) < CAR_WIDTH_M / 2 + 0.3:
                return "pedestrian"
        return ""


# ------------------------------------------------------------------ environment
_CAM_IDX = [KINEMATIC_FEATURE_NAMES.index(k) for k in CAMERA_LANE_FEATURE_NAMES]
_TRUTH_IDX = [KINEMATIC_FEATURE_NAMES.index(k) for k in MAP_LANE_FEATURE_NAMES]
_LANE_ERR_T = list(MAP_LANE_FEATURE_NAMES).index("lane_err")
_ROAD_LEFT_T = list(MAP_LANE_FEATURE_NAMES).index("road_left")


class SimEnv(GTASelfDriveEnv):
    """GTASelfDriveEnv with the game replaced by the simulator (same observations, same
    teacher hooks: ``_mapped_frame``, ``_teacher_dir``, ``_light``, ``_lane_target_left``...)."""

    def __init__(self, road_map: NaviMap, calibration: SimCalibration | str | None = None,
                 seed: Optional[int] = None, hide_map_lanes: bool = True, traffic: bool = False,
                 n_cars: tuple[int, int] = (4, 12), n_peds: tuple[int, int] = (2, 8),
                 randomize: bool = True, spawns: Optional[list] = None, graph=None,
                 ray_distances: bool = True, lane_noise: float = 1.0):
        self.road_map = road_map
        self.walls = WallMap(road_map, graph)
        self._link_index = {id(link): i for i, link in enumerate(road_map.links)}
        if calibration is None or isinstance(calibration, (str, Path)):
            calibration = SimCalibration.load(calibration or DEFAULT_CALIBRATION)
        self.calibration = calibration
        self.rng = np.random.default_rng(seed)
        self.detectors = SimDetectors(calibration, self.rng)
        self.detectors.lane_noise = lane_noise
        self.hide_map_lanes = hide_map_lanes
        self.traffic_on = traffic
        self.n_cars_range, self.n_peds_range = n_cars, n_peds
        self.traffic = Traffic(road_map, self.rng, 0, 0)
        self.randomize = randomize
        self.spawns = spawns
        # False: blocked / clear rays only, as the game script sent before 2026-12-18 (for
        # models trained on those recordings)
        self.ray_distances = ray_distances
        # attributes the game env's methods read
        self.use_camera = False
        self.camera_reader = self.rgb_reader = self.road_reader = None
        self.light_detector = self.lane_detector = "sim"
        self.junction_detector = None
        self.surface_names = None
        self.step_seconds = STEP_S
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(KINEMATIC_DIMS,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self._route_waypoints, self._current_waypoint_idx = [], 0
        self._route_progress, self._route_completed = 0.0, False
        self._current_scenario = Scenario(SIM_SCENARIO_ID, "sim", 0.0, 0.0, 0.0, 0.0, (), "simulator")
        self._last_frame = None
        self._seq = 0
        self.car = SimCar(0.0, 0.0, 0.0)
        self.params = CarParams()

    # -- the world at this moment as a perception frame
    def _phase(self, group: int) -> int:
        return light_phase_at(self._clock_s, group)

    def _frame(self, damaged: bool = False) -> PerceptionFrame:
        car = self.car
        fx, fy = car.forward
        walls = self.walls.local(car.x, car.y)
        layers = []
        p = self.params
        for k, (off, density) in enumerate(((p.near_offset_m, p.near_density), (p.far_offset_m, p.far_density))):
            if not len(walls):
                break
            keep = present_mask(walls[:, 6], self._episode_seed + 7777 * k, density)
            if k == 0:
                # Near clutter stands at the car's own kerb: in the game the 12 m rays to the left
                # are blocked 2-5% of the time vs 20-30% to the right (2026-12-19: with clutter
                # on both kerbs the sim's left 12 m rays were blocked 25% and the game's best
                # policy shied away from it, drifting off the road to the right).
                facing_left = walls[:, 4] * -fy + walls[:, 5] * fx > 0.5
                keep &= ~facing_left | present_mask(walls[:, 6], self._episode_seed + 4242, NEAR_LEFT_KEEP)
            w = walls[keep]
            layers.append(np.stack([w[:, 0] + w[:, 4] * off, w[:, 1] + w[:, 5] * off,
                                    w[:, 2] + w[:, 4] * off, w[:, 3] + w[:, 5] * off], axis=1))
        segs = np.concatenate(layers) if layers else np.zeros((0, 4))
        car_seg = self.traffic.segments() if self.traffic_on else np.zeros((0, 4))
        if len(car_seg):
            segs = np.concatenate([segs, car_seg])
        # only what a 45 m ray can reach
        if len(segs):
            near = (np.minimum(np.hypot(segs[:, 0] - car.x, segs[:, 1] - car.y),
                               np.hypot(segs[:, 2] - car.x, segs[:, 3] - car.y)) < 50.0)
            segs = segs[near]
        rays, ray_dist = cast_rays(car.x, car.y, fx, fy, segs, self.rng, self.params.ray_fail_p)
        car_e, ped_e = self.traffic.nearest(car) if self.traffic_on else (None, None)
        self._seq += 1
        return PerceptionFrame(
            sequence=self._seq, tick=self._seq, camera="sim", forward=(fx, fy),
            position=VehiclePosition(car.x, car.y, 0.0), ray_angles_deg=RAY_ANGLES_DEG, ray_ranges=RAY_RANGES,
            rays=rays, ray_dist=ray_dist if self.ray_distances else (), nearest_car=car_e, nearest_ped=ped_e,
            car_health=CarHealth(1000 if not damaged else 500, damaged),
            traffic_lights=TrafficLights(True, self._phase(1), self._phase(2)),
            timestamp_ms=self._time_ms, speed=car.v,
            extra={"front_fan": cast_front_fan(car.x, car.y, fx, fy, segs, self.rng, self.params.ray_fail_p)}
            if self.traffic_on else {})

    # -- observation with simulated detectors
    def _sim_light(self, frame: PerceptionFrame) -> tuple[float, ...]:
        light = getattr(self, "_light", None)
        cls, dist = 0, float("nan")
        if light is not None and 0.0 < light[1] <= LIGHT_DIST_EDGES[-1]:
            cls, dist = PHASE_TO_CLASS[self._phase(light[0])], float(light[1])
        probs, est = self.detectors.light(cls, dist)
        self._light_probs = None if probs is None else (probs, est)
        return self._light_memory.update(probs, est if probs is not None else float("nan"), frame.speed or 0.0)

    def _observation(self, frame: PerceptionFrame, after_perception: bool = False) -> np.ndarray:
        light_obs = self._sim_light(frame)
        full = GTASelfDriveEnv.extract_kinematic(
            frame, self._turn_ahead_deg, self._lane_target_left, self._yaw_rate_dps, self._aim_deg,
            light_obs, LANE_OBS_NONE)
        truth = np.array(full[_TRUTH_IDX], dtype=np.float64)
        off = self._road_offset()
        if off and frame.road is not None:
            # the camera sees the real road, offset from the map lane
            truth[_LANE_ERR_T] -= off / LANE_ERR_NORM_M
            truth[_ROAD_LEFT_T] = min((frame.road.left - off) / 10.0, 1.0)
        pred = self.detectors.lane(truth, self._turn_ahead_deg)
        self._lane_pred = None if pred is None else pred.astype(np.float32)
        full[_CAM_IDX] = LANE_OBS_NONE if pred is None else tuple(pred) + (1.0,)
        self._full_obs = full
        return hide_map_lane_features(full) if self.hide_map_lanes else full

    def _road_offset(self) -> float:
        lane = getattr(self, "_lane", None)
        idx = self._link_index.get(id(lane.link)) if lane is not None else None
        return 0.0 if idx is None else float(self.walls.road_offset(np.array([idx]), self._episode_seed)[0])

    # -- episode
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = options or {}
        spawn = options.get("spawn")
        if spawn is None and "scenario" not in options and self.spawns:
            spawn = self.spawns[int(self.rng.integers(len(self.spawns)))]
        if spawn is not None:
            dx, dy = spawn.nx - spawn.x, spawn.ny - spawn.y
            n = math.hypot(dx, dy) or 1.0
            fx, fy = dx / n, dy / n
            x, y = spawn.x + 2.7 * fy, spawn.y - 2.7 * fx       # the game spawns 2.7 m right
            heading = math.degrees(math.atan2(-fx, fy))
            scenario = Scenario(id=99, name="light_spawn", spawn_x=x, spawn_y=y, spawn_z=0.0,
                                spawn_heading=heading, waypoints=((spawn.x, spawn.y), (spawn.nx, spawn.ny)),
                                description="simulated spawn")
        else:
            scenario = get_scenario(int(options.get("scenario", 0)))
            x, y, heading = scenario.spawn_x, scenario.spawn_y, scenario.spawn_heading
        self.set_scenario(scenario)
        self.params = CarParams.randomized(self.rng) if self.randomize else CarParams()
        self.car = SimCar(x, y, math.radians(heading), v=float(options.get("speed", 0.0)))
        self._episode_seed = int(self.rng.integers(1 << 30))
        # As in the game, the lights' clock runs on from one drive to the next (2026-12-22).
        clock, stamp = float(self.rng.uniform(0.0, LIGHT_CYCLE_S)), 1.8e12 + float(self.rng.uniform(0, 1e9))
        if getattr(self, "_time_ms", None) is None:
            self._clock_s, self._time_ms = clock, stamp
        else:
            self._clock_s, self._time_ms = self._clock_s + 3.0 + clock / 10.0, self._time_ms + 3000.0 + clock * 100.0
        self.detectors.reset(self.params.noise_scale)
        self._light_memory = LightMemory()
        self._lane = None
        self._prev_heading = None
        self._guide = None
        self._stuck_anchor, self._stuck_s = (x, y), 0.0
        self._episode_steps, self._episode_return = 0, 0.0
        self._last_position = (x, y)
        frame = self._apply_road_map(self._frame())
        if self.traffic_on:
            n_cars = int(self.rng.integers(self.n_cars_range[0], self.n_cars_range[1] + 1))
            n_peds = int(self.rng.integers(self.n_peds_range[0], self.n_peds_range[1] + 1))
            target = self._lane_target_left if self._lane_target_left is not None else -2.7
            self.traffic.reset(self.car, self._lane, target, n_cars, n_peds)
            self._prev_heading = None
            frame = self._apply_road_map(self._frame())
        self._last_frame = frame
        self._mapped_frame = frame
        self._teacher_dir = self._teacher(frame)
        obs = self._observation(frame)
        return obs, {"scenario": scenario.id, "scenario_name": scenario.name, "reset_verified": True,
                     "params": self.params}

    def _rolling_forward(self) -> bool:
        return self.car.v >= NO_REVERSE_SPEED_MPS

    def _offroad(self, frame: PerceptionFrame) -> str:
        """Both wheels of one side more than WHEELS_PAST_EDGE_M off every road's carriageway
        (as the game's check: two wheels on the pavement / off the tarmac)."""
        car = self.car
        fx, fy = car.forward
        rx, ry = fy, -fx                                  # right
        side = HALF_TRACK_M - WHEELS_PAST_EDGE_M          # the wheel is past the edge when this point is
        axle = CAR_LENGTH_M * 0.3
        pts = [(car.x + fx * a + rx * side * k, car.y + fy * a + ry * side * k)
               for k in (1.0, -1.0) for a in (axle, -axle)]
        on = self.walls.on_road(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]),
                                self.params.kerb_shift_m, self._episode_seed)
        lane, road = self._lane, frame.road
        if lane is None or road is None:
            return ""
        # the matched lane must agree: the map has gaps (links without a navi record) where no
        # carriageway is known; off the road = off every carriageway AND past the lane's edge
        # the matched link's own kerb (links in the map's list order = WallMap's first rows)
        idx = self._link_index.get(id(lane.link))
        shift = self.params.kerb_shift_m + (KERB_WIDTH_SHARE * float(self.walls.kerb_shift(np.array([idx]), self._episode_seed)[0])
                                            if idx is not None else 0.0)
        off = self._road_offset()
        past = {"right": (lane.right_edge_m - shift + off) - (road.left - HALF_TRACK_M) > WHEELS_PAST_EDGE_M,
                "left": (road.left + HALF_TRACK_M) - (lane.left_edge_m + shift + off) > WHEELS_PAST_EDGE_M}
        for k, name in ((0, "right"), (2, "left")):
            if not on[k] and not on[k + 1] and past[name]:
                where = f", left {road.left:.1f} m, edges {lane.right_edge_m:.1f}/{lane.left_edge_m:.1f}"
                return f"sim kerb: {name} wheels off the road{where}, kerb shift {shift:+.2f}"
        return ""

    def step(self, action, pedal: float | None = None):
        if not self.action_space.contains(action):
            raise ValueError("action outside discrete action space")
        throttle, steer = ACTIONS[int(action)]
        if pedal is not None:
            throttle = float(pedal)
        if throttle < 0.0 and not self._rolling_forward():
            throttle = 0.0
        p = self.params
        dt = float(np.clip(self.rng.normal(p.dt_s, p.dt_jitter_s), 0.05, 0.16))
        self.car.step(throttle, steer, dt, p, self.rng)
        self._clock_s += dt
        self._time_ms += dt * 1000.0
        if self.traffic_on:
            target = self._lane_target_left if self._lane_target_left is not None else -2.7
            self.traffic.step(dt, self.car, self._lane, target, self._phase)
        hit = self.traffic.collision(self.car) if self.traffic_on else ""
        frame = self._apply_road_map(self._frame(damaged=bool(hit)))
        teacher_dir = getattr(self, "_teacher_dir", None)
        self._teacher_dir = self._teacher(frame)
        self._last_frame = frame
        self._mapped_frame = frame
        x, y = self.car.x, self.car.y
        if self._route_waypoints:
            self._route_progress = max(self._route_progress, self._compute_route_progress(frame))
        self._episode_steps += 1

        terminated = truncated = False
        reason, detail = "", ""
        if hit:
            terminated, reason, detail = True, "collision", hit
        if not terminated:
            off = self._offroad(frame)
            if off:
                terminated, reason, detail = True, "offroad", off
        if not terminated and self._route_completed:
            terminated, reason = True, "route_completed"
        if not terminated:
            ax, ay = self._stuck_anchor
            if math.hypot(x - ax, y - ay) > 4.0 or self._waiting_at_light(frame):
                self._stuck_anchor, self._stuck_s = (x, y), 0.0
            else:
                self._stuck_s += dt
                if self._stuck_s >= STUCK_S:
                    truncated, reason = True, "stuck"
        obs = self._observation(frame, after_perception=True)
        info = {
            "termination_reason": reason, "route_progress_m": self._route_progress,
            "route_completed": self._route_completed, "speed_mps": frame.speed,
            "target_speed_mps": self._target_speed(), "turn_ahead_deg": self._turn_ahead_deg,
            "teacher_steer": teacher_dir, "action_steer": int(np.sign(steer)),
            "collision_source": hit, "offroad_cause": detail if reason == "offroad" else "",
            "is_success": reason == "route_completed", "dt_s": dt,
        }
        if terminated or truncated:
            road = frame.road
            info["episode_end"] = {
                "scenario": self._current_scenario.id, "scenario_name": self._current_scenario.name,
                "termination_reason": reason, "detail": detail, "steps": self._episode_steps,
                "position": [round(x, 1), round(y, 1)],
                "lane_offset_m": round(road.left - self._lane_target_left, 2)
                if road is not None and self._lane_target_left is not None else None,
                "route_progress_m": round(self._route_progress, 1), "simulated": True,
            }
        return obs, 0.0, terminated, truncated, info

    def close(self):
        pass

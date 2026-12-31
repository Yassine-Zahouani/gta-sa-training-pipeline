"""Canonical sensor, observation, and action schema for GTA SA autonomous driving.

This module is the single source of truth for:
  1. Valid ray meanings: 0.0 = blocked, 1.0 = clear, 0.5 = failed/unknown.
  2. Ray geometry: 8 angles x 2 ranges = 16 physical LiDAR slots.
  3. Kinematic observation order (KINEMATIC_DIMS = 29 dimensions).
  4. Discrete action space mappings.
  5. Deterministic schema fingerprinting to prevent incompatible checkpoints/datasets.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from typing import Any, Mapping

# 1. Truthful ray semantics:
RAY_BLOCKED = 0.0
RAY_CLEAR = 1.0
RAY_FAILED = 0.5
VALID_RAY_VALUES = frozenset({RAY_BLOCKED, RAY_FAILED, RAY_CLEAR})

# 2. Canonical ray geometry:
RAY_ANGLES_DEG: tuple[float, ...] = (-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0)
RAY_RANGES: tuple[float, ...] = (12.0, 40.0)
# (range_metres, probe_height_metres, launch_start_metres_ahead)
RAY_PROBES: tuple[tuple[float, float, float], ...] = (
    (12.0, 0.35, 3.2),  # near + low band
    (40.0, 0.6, 2.5),   # far + horizon band
)
NUM_RAYS = len(RAY_ANGLES_DEG) * len(RAY_RANGES)  # 16

# 3. Canonical discrete action space: (throttle, steering)
ACTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),    # 0: Coast / Idle
    (0.35, 0.0),   # 1: Gentle forward
    (0.65, 0.0),   # 2: Standard cruise
    (0.0, 1.0),    # 3: Steer right, full lock (tight corners; 0.5 turned too wide
    (0.0, -1.0),   # 4: Steer left, full lock   for 90-degree junctions, 2026-11-23)
    (-0.35, 0.0),  # 5: Reverse / brake
    (0.35, 0.5),   # 6: Forward right
    (0.35, -0.5),  # 7: Forward left
    # 8-9 (2026-11-29): gentle throttle on full lock, for slow tight turns (pulling
    # away from a light into a junction, a T-junction wall ahead). Half lock (6-7)
    # swung wide there and full lock without throttle (3-4) stalls the car.
    (0.35, 1.0),   # 8: Creep right, full lock
    (0.35, -1.0),  # 9: Creep left, full lock
)

# 4. Canonical kinematic feature names:
# Schema v3 (2026-11-23): the world heading (forward_x / forward_y) only let the
# policy tell routes apart, and lane position / heading error reached it as
# ~0.03-sized values it never learned to use (its steering ignored them). Slots
# 0-1 now carry the lane-keeping signals and the heading error uses a tighter scale.
KINEMATIC_BASE_NAMES = (
    "lane_err",     # (lane offset - target lane centre) / LANE_ERR_NORM_M; + = left of it
    "yaw_rate",     # turning rate / YAW_RATE_NORM_DPS; + = turning left
    "road_left",
    "road_dir_err",
    "car_range",
    "ped_range",
    "car_damaged",
)

RAY_FEATURE_NAMES = tuple(
    f"ray_{int(angle)}deg_{int(ray_range)}m"
    for angle in RAY_ANGLES_DEG
    for ray_range in RAY_RANGES
)

ROAD_EDGE_FEATURE_NAMES = (
    "prox_right",
    "prox_left",
    "clear_right",
    "clear_left",
)

# Appended in schema v2: without its own speed and the curve ahead the policy
# cannot learn to slow for bends (v1 policies drove flat out into the kerb).
DYNAMICS_FEATURE_NAMES = (
    "speed",        # m/s of game time / SPEED_NORM_MPS, clipped to [0, 1]
    "turn_ahead",   # signed road turn over the next TURN_AHEAD_M, / 90 deg; + = left
    # Schema v4: bearing of the target lane's centre AIM_DISTANCES_M ahead along
    # the road (/ AIM_NORM_DEG, + = left). The lane-keeping teacher steers by this
    # angle; without it the policy could not tell where a sharp corner starts and
    # failed every 90-degree corner it had not memorised (2026-11-23, DAgger it5-7).
    "aim_8m",
    "aim_20m",
)
AIM_DISTANCES_M = (8.0, 20.0)
AIM_NORM_DEG = 90.0
SPEED_NORM_MPS = 30.0
TURN_AHEAD_M = 30.0
LANE_ERR_NORM_M = 1.8       # +-1 where the wheels reach the pavement
YAW_RATE_NORM_DPS = 45.0
DIR_ERR_NORM_DEG = 30.0     # road_dir_err: + = car turned clockwise (right) of travel

# Schema v5 (2026-11-24): what the camera light detector (light_detector.py) sees.
# The policy gets no game light state: it has to stop on what it SEES.
LIGHT_FEATURE_NAMES = (
    "light_red",    # detector probability of a red / amber / green light ahead
    "light_amber",
    "light_green",
    "light_dist",   # 1 - P(light) * (1 - distance / LIGHT_DIST_NORM_M): 1 = no light / far
    # Schema v6: fading memory of red (incl. amber) / green seen (LightMemory). A red
    # lasts up to 23 s and leaves the frame at the stop line; without memory the
    # v5 policy stopped, then drove off on red (DAgger lt4, 2026-11-24).
    "red_memory",
    "green_memory",
)
LIGHT_DIST_NORM_M = 60.0
# Memory half-life (seconds of policy steps at LIGHT_MEMORY_STEP_S each).
LIGHT_MEMORY_HALF_LIFE_S = 3.0
LIGHT_MEMORY_STEP_S = 0.08
# What "nothing seen" looks like; also used for recordings made without the camera.
LIGHT_OBS_NONE: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)

# Schema v7 (2026-11-29): what the lane detector (lane_detector.py) reads from the
# road camera - its estimates of the map's lane features, same scales - and whether
# the map's own lane features are present. Training hides the map features on part
# of the sequences (bc_pretrain --map-dropout, map_available = 0), so the policy can
# also drive from the camera alone, as the real RC car will have to.
MAP_LANE_FEATURE_NAMES = ("lane_err", "road_left", "road_dir_err", "turn_ahead", "aim_8m", "aim_20m")
CAMERA_LANE_FEATURE_NAMES = ("cam_lane_err", "cam_road_left", "cam_dir_err", "cam_turn_ahead",
                             "cam_aim_8m", "cam_aim_20m", "map_available")
# No lane detector / no fresh road frame: estimates 0, map present.
LANE_OBS_NONE: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

# Schema v8 (2026-12-07): sat-nav style route instruction, what a real car gets from
# GPS navigation: the route turns left / right by more than NAV_TURN_DEG within the
# next TURN_AHEAD_M. Without it a camera-only policy cannot know which way to go at a
# junction.
NAV_FEATURE_NAMES = ("nav_left", "nav_right")
NAV_TURN_DEG = 35.0
# Version 2 (2026-12-08): graded instead of on/off. v11 left the road at most junction
# turns: a 0/1 flag above 35 deg said neither how sharp the turn is nor when it starts.
# Now each side ramps from 0 (bends under NAV_DEADZONE_DEG, which a sat-nav does not
# announce) to 1 at NAV_FULL_DEG; as the car nears the turn the route's turn within
# TURN_AHEAD_M grows, so the value also counts down to the turn like a sat-nav.
NAV_VERSION = 2
NAV_DEADZONE_DEG = 15.0
NAV_FULL_DEG = 90.0

# Real-world mode: the policy gets only what a real car has - camera (lane detector,
# light detector), lidar (the rays), its own state (speed, yaw rate, damage) and the
# sat-nav instruction. Everything read from the game's road map is hidden (zeros,
# map_available = 0); the teacher still uses the map for its labels.
MAP_DERIVED_FEATURE_NAMES = MAP_LANE_FEATURE_NAMES + ROAD_EDGE_FEATURE_NAMES


def nav_features(turn_ahead_deg: float) -> tuple[float, float]:
    """(nav_left, nav_right) from the route's signed turn ahead (+ = left), each in [0, 1]."""
    g = min(1.0, max(0.0, (abs(turn_ahead_deg) - NAV_DEADZONE_DEG) / (NAV_FULL_DEG - NAV_DEADZONE_DEG)))
    return (g, 0.0) if turn_ahead_deg > 0 else (0.0, g)


KINEMATIC_FEATURE_NAMES: tuple[str, ...] = (
    KINEMATIC_BASE_NAMES + RAY_FEATURE_NAMES + ROAD_EDGE_FEATURE_NAMES + DYNAMICS_FEATURE_NAMES
    + LIGHT_FEATURE_NAMES + CAMERA_LANE_FEATURE_NAMES + NAV_FEATURE_NAMES
)
KINEMATIC_DIMS = len(KINEMATIC_FEATURE_NAMES)
assert KINEMATIC_DIMS == 46, f"Expected 46 features, got {KINEMATIC_DIMS}"


class LightMemory:
    """Turns the detector output of each step into LIGHT_FEATURE_NAMES.

    The detector output is smoothed over a few steps (SMOOTH) so single-frame
    misreads don't flip the state. The memories fade with LIGHT_MEMORY_HALF_LIFE_S;
    seeing green clears the red memory and seeing red / amber clears the green one.
    Crossing latch (2026-11-26): once a green light is seen close by while moving,
    the car is crossing that junction, and for the next PASS_LATCH_M metres the red
    and amber of the cross street's lights are not ours, so they are ignored.
    Used live (env) and to rebuild recorded steps from their stored detector
    output, so both agree; VERSION marks recordings built with this logic.
    """

    VERSION = 2
    DECAY = 0.5 ** (LIGHT_MEMORY_STEP_S / LIGHT_MEMORY_HALF_LIFE_S)
    SMOOTH = 0.6                 # weight of the previous smoothed output
    PASS_NEAR_M = 14.0           # green seen closer than this while moving: crossing
    PASS_MIN_SPEED_MPS = 3.0
    PASS_LATCH_M = 30.0

    def __init__(self):
        self.red = self.green = 0.0
        self.smooth = None
        self.latch_m = 0.0

    def update(self, probs, dist_m: float, speed_mps: float = 0.0) -> tuple[float, ...]:
        """``probs`` over none/red/amber/green (None or NaN = no fresh camera frame)."""
        speed = float(speed_mps) if np.isfinite(speed_mps) else 0.0
        self.latch_m = max(0.0, self.latch_m - speed * LIGHT_MEMORY_STEP_S)
        if probs is None or not np.all(np.isfinite(probs)):
            self.red *= self.DECAY
            self.green *= self.DECAY
            return LIGHT_OBS_NONE[:4] + (self.red, self.green)
        p = np.asarray(probs, dtype=np.float64)
        self.smooth = p if self.smooth is None else self.SMOOTH * self.smooth + (1.0 - self.SMOOTH) * p
        p_none, p_red, p_amber, p_green = (float(v) for v in self.smooth)
        if (p_green >= 0.5 and np.isfinite(dist_m) and dist_m < self.PASS_NEAR_M
                and speed > self.PASS_MIN_SPEED_MPS):
            self.latch_m = self.PASS_LATCH_M
        if self.latch_m > 0.0:                      # crossing: other streets' reds are not ours
            p_none, p_red, p_amber = p_none + p_red + p_amber, 0.0, 0.0
        stop = p_red + p_amber
        self.red = max(stop, self.DECAY * self.red * (1.0 - p_green))
        self.green = max(p_green, self.DECAY * self.green * (1.0 - stop))
        near = min(1.0, max(0.0, float(dist_m) / LIGHT_DIST_NORM_M)) if np.isfinite(dist_m) else 1.0
        return (p_red, p_amber, p_green, 1.0 - (1.0 - p_none) * (1.0 - near), self.red, self.green)


def light_features(probs, dist_m: float) -> tuple[float, ...]:
    """One step's LIGHT_FEATURE_NAMES with no memory of earlier steps."""
    return LightMemory().update(probs, dist_m)


def compute_sensor_schema(use_camera: bool = False) -> dict[str, Any]:
    """Return a JSON-serializable canonical dictionary representing the schema."""
    return {
        "schema_version": 8,
        "ray_meanings": {
            "blocked": RAY_BLOCKED,
            "clear": RAY_CLEAR,
            "failed": RAY_FAILED,
        },
        "ray_angles_deg": list(RAY_ANGLES_DEG),
        "ray_ranges": list(RAY_RANGES),
        "ray_probes": [list(probe) for probe in RAY_PROBES],
        "num_rays": NUM_RAYS,
        "kinematic_feature_names": list(KINEMATIC_FEATURE_NAMES),
        "kinematic_dims": len(KINEMATIC_FEATURE_NAMES),
        "actions": [list(action) for action in ACTIONS],
        "use_camera": bool(use_camera),
    }


def compute_schema_fingerprint(use_camera: bool = False) -> str:
    """Compute a deterministic SHA-256 fingerprint for this sensor schema configuration."""
    canonical_dict = compute_sensor_schema(use_camera=use_camera)
    canonical_json = json.dumps(canonical_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def validate_schema_fingerprint(expected_fingerprint: str, candidate_fingerprint: str) -> None:
    """Raise ValueError if the candidate fingerprint does not match expected."""
    if expected_fingerprint != candidate_fingerprint:
        raise ValueError(
            f"Sensor schema fingerprint mismatch:\n"
            f"  Expected:  {expected_fingerprint}\n"
            f"  Candidate: {candidate_fingerprint}\n"
            "The model checkpoint or dataset was created with a different sensor/action schema. "
            "Reusing it would feed corrupted observations or misaligned actions."
        )

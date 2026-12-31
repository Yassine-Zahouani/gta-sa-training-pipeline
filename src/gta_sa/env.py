"""Live GTA SA Gymnasium adapter. Opt-in; no control is enabled by default."""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .camera import CameraReader
from .control import ControlError, MemoryActionTransport, find_control_event
from .perception import PerceptionFrame, PerceptionTailReader, RoadFrame
from .road_graph import LanePosition, NaviMap
from .surfaces import OFFROAD, ROAD, SIDEWALK, classify_surface
from . import teacher as teacher_mod
from .teacher import lane_keep_steer
from .scenarios import Scenario, SCENARIOS, TRAINING_SCENARIO_IDS, get_scenario
from .schema import (
    ACTIONS,
    KINEMATIC_DIMS,
    KINEMATIC_FEATURE_NAMES,
    AIM_DISTANCES_M,
    AIM_NORM_DEG,
    DIR_ERR_NORM_DEG,
    LANE_ERR_NORM_M,
    SPEED_NORM_MPS,
    TURN_AHEAD_M,
    YAW_RATE_NORM_DPS,
    LIGHT_OBS_NONE,
    LANE_OBS_NONE,
    MAP_LANE_FEATURE_NAMES,
    MAP_DERIVED_FEATURE_NAMES,
    nav_features,
    KINEMATIC_FEATURE_NAMES,
    LightMemory,
    RAY_ANGLES_DEG,
    RAY_RANGES,
    compute_schema_fingerprint,
    validate_schema_fingerprint,
)

# A post-reset frame further than this from the scenario start still shows the
# car where the previous episode ended (the game spawns at the nearest road node).
RESET_TOLERANCE_M = 30.0
# Same half road width the observation's edge-proximity features use.
ROAD_HALF_WIDTH_M = 5.5
# The AI's lane width (gta_sa.exe 0x434900): on a two-way road with no median the
# first lane's centre is half a lane right of the centre line.
# See reports/ghidra_perception_findings.md section 2.
LANE_WIDTH_M = 5.4
RIGHT_LANE_CENTRE_M = 0.5 * LANE_WIDTH_M
# Beyond the road edge by this much counts as off-road (5.5 + 2.5 = the old ±8 m).
# Used when the ground under the wheels is unknown.
OFFROAD_MARGIN_M = 2.5
# With wheels on known road surface (tarmac, concrete …), only this far past the
# lane edge ends the episode: GTA roads have parking strips and wide junctions.
ON_TARMAC_MARGIN_M = 8.0
# Wheels on grass/dirt/sand/pavement needed to call the car off the road; one
# wheel clipping a kerb is not enough.
OFFROAD_WHEELS = 2
# Speeds in metres per second of game time (Car.getSpeed).
IDLE_SPEED_MPS = 0.5
SPIN_SPEED_MPS = 1.0
# Target speed: urban cruise on straights, down to a slow corner speed when the
# road ahead turns TARGET_SLOW_TURN_DEG or more (in the next TURN_AHEAD_M).
TARGET_STRAIGHT_MPS = 14.0    # ~50 km/h
TARGET_CORNER_MPS = 7.0       # ~25 km/h
TARGET_SLOW_TURN_DEG = 60.0
# With no road link matched, the teacher keeps following its last path this many frames.
GUIDE_HOLD_FRAMES = 40
# Frames further apart than this (pause, reset) give no turning rate.
YAW_RATE_MAX_GAP_S = 0.5
# The AI stops this far before a non-green light's stop point (0x49d641).
LIGHT_STOP_ZONE_M = 12.0
# How far ahead along the road the next traffic light is looked up.
LIGHT_SEARCH_M = 60.0
# Scenario id reported for road-map spawns (reset(options={"spawn": ...})).
SPAWN_SCENARIO_ID = 99
# Older colour-camera frames than this read as "no light seen" (game paused / no plugin).
LIGHT_FRAME_MAX_AGE_MS = 1000.0
# Consecutive stale camera steps (~3 s at 0.08 s/step) before a drive is aborted when
# abort_on_stale_camera is set: see GTASelfDriveEnv._count_stale.
STALE_CAMERA_ABORT_STEPS = 40


class CameraStalled(RuntimeError):
    """The camera plugin stopped delivering frames (game paused / not rendering)."""
# Standing still anywhere before a non-green light that is in sight is waiting, not
# being stuck. Was 20 m: policies that stop early (or queue) 20-55 m before a long red
# were cut off as "stuck" (held-out light spawns, 2026-12-09: 6 of 30 runs).
LIGHT_WAIT_ZONE_M = LIGHT_SEARCH_M


# Lane-centring reward reaches 0 this far from the lane centre (the right wheels
# reach the kerb ~1.5 m off centre on a 5.4 m lane).
LANE_CENTRE_TOL_M = 1.2
# Moving away from the lane centre is penalised once more than this far off it.
LANE_DRIFT_DEADBAND_M = 0.5

# Steps of position/lane/speed/action history kept for the episode-end log.
EPISODE_TRACE_STEPS = 20

# gtasa_control.js writes the ack time as Date.now() % 0xFFFFFFFF (not 2**32).
ACK_CLOCK_MODULUS = 0xFFFFFFFF


def target_speed(turn_ahead_deg: float) -> float:
    """Target speed (m/s): urban cruise on straights, slower before sharp turns."""
    sharpness = min(1.0, abs(turn_ahead_deg) / TARGET_SLOW_TURN_DEG)
    return TARGET_STRAIGHT_MPS - (TARGET_STRAIGHT_MPS - TARGET_CORNER_MPS) * sharpness


_MAP_LANE_IDX = [KINEMATIC_FEATURE_NAMES.index(k) for k in MAP_DERIVED_FEATURE_NAMES]
_MAP_AVAILABLE_IDX = KINEMATIC_FEATURE_NAMES.index("map_available")


def hide_map_lane_features(obs: np.ndarray) -> np.ndarray:
    """The observation without anything read from the road map (zeros, map_available 0):
    the real-world mode, camera + lidar + car state + sat-nav only.

    Works on one observation or a batch (last axis = features).
    """
    out = np.array(obs, dtype=np.float32, copy=True)
    out[..., _MAP_LANE_IDX] = 0.0
    out[..., _MAP_AVAILABLE_IDX] = 0.0
    return out


# Below this forward speed the brake action is sent as coast: in GTA the brake key
# reverses a stopped car, and the policy then backed away from red lights (2026-11-29).
NO_REVERSE_SPEED_MPS = 1.0


def _xy(position) -> tuple[float, float]:
    if isinstance(position, dict):
        return float(position.get("x")), float(position.get("y"))
    return float(position.x), float(position.y)


def _in_path(entity, max_front: float, half_width: float) -> bool:
    """True when a detected entity is alongside or ahead, inside our own lane corridor."""
    return (entity is not None and entity.range > 0
            and -1.0 < entity.front < max_front and abs(entity.left) < half_width)


def _bearing_deg(fx: float, fy: float, dx: float, dy: float) -> float:
    """Angle of (dx, dy) relative to the heading (fx, fy), degrees, + = to the left."""
    return math.degrees(math.atan2(fx * dy - fy * dx, fx * dx + fy * dy))


def road_edge_features(left: float) -> tuple[float, float, float, float]:
    """prox_right, prox_left, clear_right, clear_left for a lateral road offset."""
    dist_right = max(0.0, 5.5 + left)
    dist_left = max(0.0, 5.5 - left)
    prox_right = min(1.0, max(0.0, (2.5 - dist_right) / 2.5)) if dist_right < 2.5 else 0.0
    prox_left = min(1.0, max(0.0, (2.5 - dist_left) / 2.5)) if dist_left < 2.5 else 0.0
    return (prox_right, prox_left,
            min(1.0, max(0.0, dist_right / 5.5)), min(1.0, max(0.0, dist_left / 5.5)))


class RoadObserver:
    """The policy observation for a perception frame, without a game connection.

    Used for recording expert drives and replaying logs: it runs the exact same
    road-map transform and feature extraction as :class:`GTASelfDriveEnv`, so
    recorded observations match what the policy sees in training.
    """

    def __init__(self, road_map: Optional[NaviMap]):
        self.road_map = road_map
        self.reset()

    def reset(self) -> None:
        """Forget the previous link (call after a teleport / new episode)."""
        self._lane = None
        self._lane_target_left = None
        self._light = None
        self._turn_ahead_deg = 0.0
        self._prev_heading = None
        self._yaw_rate_dps = 0.0
        self._guide = None

    def observe(self, frame: PerceptionFrame) -> tuple[np.ndarray, PerceptionFrame]:
        frame = self._apply_road_map(frame)
        return GTASelfDriveEnv.extract_kinematic(
            frame, self._turn_ahead_deg, self._lane_target_left, self._yaw_rate_dps,
            self._aim_deg), frame


class GTASelfDriveEnv(gym.Env):
    """One action step advances the game for ``step_seconds`` and scores sensors.

    Reward contract: driving in a lane of your own direction earns reward; the
    opposite side or a one-way road the wrong way is penalized; damage events and
    vehicles/peds close in your path are penalized. With a ``road_map`` (the
    game's NODES*.DAT link data) lanes, road edges and traffic lights follow the
    game's own rules; see reports/ghidra_perception_findings.md.
    """
    metadata = {"render_modes": []}
    ACTIONS = ACTIONS

    @classmethod
    def get_schema_fingerprint(cls, use_camera: bool = False) -> str:
        """Return the deterministic schema fingerprint for the requested camera mode."""
        return compute_schema_fingerprint(use_camera=use_camera)

    def __init__(self, log_path: str, enabled: bool = False, process: Any = None,
                 address: int | None = None, step_seconds: float = 0.08,
                 reward_config: dict | None = None, use_camera: bool = False,
                 road_map: Optional[NaviMap] = None,
                 surface_names: Optional[list[str]] = None,
                 light_detector: Optional[str] = None, lane_detector: Optional[str] = None,
                 hide_map_lanes: bool = False, junction_detector: Optional[str] = None):
        super().__init__()
        # Colour camera + traffic-light detector feeding the light_* features.
        # Lane detector on the road camera (schema v7). hide_map_lanes: the policy gets
        # no map lane features (map_available = 0) and must drive by the camera's.
        self.lane_detector = self.road_reader = None
        self.hide_map_lanes = hide_map_lanes
        if lane_detector:
            from .camera import RoadCameraReader
            from .lane_detector import LaneDetector
            self.lane_detector = LaneDetector(lane_detector)
            self.road_reader = RoadCameraReader()
        self.light_detector = self.rgb_reader = None
        if light_detector:
            from .camera import RgbCameraReader
            from .light_detector import LightDetector
            self.light_detector = LightDetector(light_detector)
            self.rgb_reader = RgbCameraReader()
        # Road-camera distance to the next light (src/gta_sa/junction_detector.py): replaces
        # the light detector's distance, which the dash camera cannot judge (2026-12-13).
        self.junction_detector = None
        if junction_detector:
            from .camera import RoadCameraReader
            from .junction_detector import JunctionDetector
            self.junction_detector = JunctionDetector(junction_detector)
            if self.road_reader is None:
                self.road_reader = RoadCameraReader()
        self.log_path = Path(log_path)
        # surfinfo.dat names by id; with them, off-road follows the ground under
        # the wheels instead of a fixed distance from the lane.
        self.surface_names = surface_names
        # The game's own lane/light data (NODES*.DAT). Without it the road frame
        # falls back to the 03D3 node heading, which is fixed per road rather than
        # per travel direction, and traffic lights are not scored.
        self.road_map = road_map
        self._lane: Optional[LanePosition] = None
        self._lane_target_left: Optional[float] = None
        self._light: Optional[tuple[int, float]] = None
        self.enabled = bool(enabled)
        if not self.enabled:
            raise RuntimeError("live driving requires explicit enabled=True")
        if step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        self.step_seconds = step_seconds
        self.use_camera = bool(use_camera)
        self.schema_fingerprint = compute_schema_fingerprint(use_camera=self.use_camera)
        self.config = {
            "forward_progress": 2.0,
            # +1 on the lane centre, 0 at LANE_CENTRE_TOL_M off, down to -1 beyond.
            "lane_centre": 1.0,
            # Per metre per step moved away from the lane centre once more than
            # LANE_DRIFT_DEADBAND_M off it (typical drift 0.07-0.25 m/step).
            "lane_drift_penalty": -4.0,
            "lane_cruising_bonus": 0.5,
            "left_lane": -1.0,
            "offroad_penalty": -10.0,
            "barrier_warning": -2.0,
            "barrier_penalty": -15.0,
            "heading_alignment": 0.5,
            # Steering vs the lane-keeping teacher (src/gta_sa/teacher.py): + when the
            # action steers the way it would, - when it steers the opposite way.
            # Without it the cloned steering faded during RL (agreement 0.58 ->
            # 0.50, 2026-11-23 run 32) and the car settled against the right kerb.
            "teacher_steer": 0.3,
            "standing_penalty": -3.0,
            "spin_penalty": -0.5,
            # Per m/s above the target speed, uncapped. Progress pay stops growing
            # at the target speed (speed_factor in _reward), so this is a net loss
            # at any speed over target and grows before bends (target 7 m/s).
            "overspeed_penalty": -0.5,
            "obstacle_ahead_penalty": -3.0,
            "hit_car_penalty": -30.0,
            "hit_ped_penalty": -50.0,
            "damage": -20.0,
            "near_car": -5.0,
            "near_ped": -10.0,
            "traffic_light": 0.35,
            "steer_jerk_penalty": -0.05,
            "route_completion_bonus": 15.0,
            "wrong_way_penalty": -3.0,
        }
        if reward_config:
            self.config.update(reward_config)
        if self.use_camera:
            self.camera_reader: CameraReader | None = CameraReader()
            self.observation_space = spaces.Dict({
                "camera": spaces.Box(low=0.0, high=1.0, shape=(1, 84, 84), dtype=np.float32),
                "kinematic": spaces.Box(low=-1.0, high=1.0, shape=(KINEMATIC_DIMS,), dtype=np.float32),
            })
        else:
            self.camera_reader = None
            self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(KINEMATIC_DIMS,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.ACTIONS))
        if address is None:
            event = find_control_event(self.log_path)
            address, block_size = event.address, event.size
        else:
            block_size = 32
        self.transport = (MemoryActionTransport(process, address, enabled=True, size=block_size)
                          if process is not None
                          else MemoryActionTransport.attach(address, enabled=True, size=block_size))
        self._perception_reader = PerceptionTailReader(self.log_path)
        self._perception_reader.seek_to_end()
        self._last_percept = 0
        self._last_damage = False
        self._prev_steer = 0.0
        self._prev_lane_left: float | None = None
        self._last_frame: PerceptionFrame | None = None
        self._last_position: tuple[float, float] | None = None
        self._last_camera_frame_id = 0
        self._step_count = 0
        self._episode_return = 0.0
        self._episode_steps = 0
        self._stuck_anchor: tuple[float, float] | None = None
        self._stuck_time: float = time.monotonic()
        # Timestamp synchronization fields
        self._last_command_tick: int = -1
        self._last_ack_tick: int = -1
        self._last_perception_tick: int = -1
        self._last_camera_timestamp_ms: int = 0
        self._last_perception_timestamp_ms: int = 0
        self._camera_to_perception_delta: float = 0.0
        # Route goal system
        self._current_scenario: Scenario | None = None
        self._route_waypoints: list[tuple[float, float]] = []
        self._current_waypoint_idx: int = 0
        self._route_progress: float = 0.0
        self._route_completed: bool = False
        self._stuck_route_progress: float = 0.0
        self._scenario_cursor: int = 0
        # Reset handshake
        self._reset_requested: bool = False
        self._reset_acknowledged: bool = False
        self._episode_terminated: bool = False
        self._termination_reason: str = ""

    def _read_frame(self) -> PerceptionFrame:
        deadline = time.monotonic() + max(10.0, self.step_seconds * 10)
        while time.monotonic() < deadline:
            frames = self._perception_reader.poll()
            if frames:
                self._last_frame = frames[-1]
                return self._last_frame
            time.sleep(0.01)
        raise TimeoutError("no fresh perception frame; verify gtasa_perception.js is running")

    @staticmethod
    def extract_kinematic(frame: PerceptionFrame, turn_ahead_deg: float = 0.0,
                          lane_target_left: Optional[float] = None,
                          yaw_rate_dps: float = 0.0,
                          aim_deg: tuple[float, ...] = (0.0, 0.0),
                          light_obs: tuple[float, ...] = LIGHT_OBS_NONE,
                          lane_obs: tuple[float, ...] = LANE_OBS_NONE) -> np.ndarray:
        rays = [v for row in frame.rays for v in row]
        # Preserve the sensor's own verdict: 0.0 blocked, 1.0 clear, 0.5 failed.
        # A failed ray (0.5) is NOT remapped to blocked (0.0) - the policy must
        # see sensor failures as their own signal, never as fabricated obstacles.
        normalized_rays = [float(v) for v in rays]
        # Lidar distances (2026-12-18): where a ray hits, as a fraction of its range (1 =
        # clear), in place of the blocked / clear flag; a failed probe keeps its flag.
        dists = [v for row in getattr(frame, "ray_dist", ()) for v in row]
        if len(dists) == len(normalized_rays):
            normalized_rays = [d if d >= 0.0 else r for d, r in zip(dists, normalized_rays)]
        car = frame.nearest_car
        ped = frame.nearest_ped
        road = frame.road


        if lane_target_left is None:
            lane_target_left = -RIGHT_LANE_CENTRE_M
        fields = [
            (road.left - lane_target_left) / LANE_ERR_NORM_M if road else 0.0,
            yaw_rate_dps / YAW_RATE_NORM_DPS,
            min(road.left / 10.0, 1.0) if road else 0.0,
            road.dir_err_deg / DIR_ERR_NORM_DEG if road else 0.0,
            min(car.range / 60.0, 1.0) if car else 1.0,
            min(ped.range / 60.0, 1.0) if ped else 1.0,
            float(frame.car_health.damaged) if frame.car_health else 0.0,
        ]
        fields.extend(normalized_rays[:16])
        fields.extend(road_edge_features(road.left if road else 0.0))
        fields.append(min(1.0, (frame.speed or 0.0) / SPEED_NORM_MPS))
        fields.append(turn_ahead_deg / 90.0)
        fields.extend(a / AIM_NORM_DEG for a in aim_deg)
        fields.extend(light_obs)
        fields.extend(lane_obs)
        fields.extend(nav_features(turn_ahead_deg))
        padded = (fields + [0.0] * KINEMATIC_DIMS)[:KINEMATIC_DIMS]
        return np.clip(np.asarray(padded, dtype=np.float32), -1.0, 1.0)

    def _observation(self, frame: PerceptionFrame, after_perception: bool = False) -> np.ndarray | dict:
        kin_obs = GTASelfDriveEnv.extract_kinematic(
            frame, getattr(self, "_turn_ahead_deg", 0.0),
            getattr(self, "_lane_target_left", None), getattr(self, "_yaw_rate_dps", 0.0),
            getattr(self, "_aim_deg", (0.0,) * len(AIM_DISTANCES_M)),
            GTASelfDriveEnv._see_light(self, frame),   # works on test stubs too
            GTASelfDriveEnv._see_lane(self))
        self._full_obs = kin_obs   # with the map features: labels for the lane detector
        if getattr(self, "hide_map_lanes", False):
            kin_obs = hide_map_lane_features(kin_obs)
        if getattr(self, "use_camera", False) and self.camera_reader is not None:
            deadline = time.monotonic() + max(0.5, self.step_seconds * 4)
            cam_frame, frame_id, cam_timestamp_ms = self.camera_reader.get_latest_frame()
            required_frame_id = max(self._last_camera_frame_id, frame_id if after_perception else 0)
            while frame_id <= required_frame_id and time.monotonic() < deadline:
                time.sleep(0.005)
                cam_frame, frame_id, cam_timestamp_ms = self.camera_reader.get_latest_frame()
            if frame_id <= required_frame_id:
                raise TimeoutError("GTA camera frame did not advance after 0.5 seconds")
            self._last_camera_frame_id = frame_id
            self._last_camera_timestamp_ms = cam_timestamp_ms
            raw_percept_ts = getattr(frame, "timestamp_ms", 0)
            percept_ts = raw_percept_ts if raw_percept_ts is not None else 0
            if percept_ts > 0 and cam_timestamp_ms and cam_timestamp_ms > 0:
                self._camera_to_perception_delta = abs(float(cam_timestamp_ms) - float(percept_ts)) / 1000.0
            else:
                self._camera_to_perception_delta = 0.0
            return {"camera": cam_frame, "kinematic": kin_obs}
        return kin_obs
    def _see_lane(self) -> tuple[float, ...]:
        """Lane features from the road camera + lane detector (LANE_OBS_NONE without one).

        A road frame older than LIGHT_FRAME_MAX_AGE_MS reads as "no estimate" (zeros).
        """
        detector, cam = getattr(self, "lane_detector", None), getattr(self, "road_reader", None)
        self._lane_pred = None
        if detector is None or cam is None:
            return LANE_OBS_NONE
        try:
            img, _, unix_ms = cam.get_latest_frame()
        except RuntimeError:
            img, unix_ms = None, 0
        if img is None or not unix_ms or abs(time.time() * 1000.0 - unix_ms) > LIGHT_FRAME_MAX_AGE_MS:
            self._stale_lane_frames = getattr(self, "_stale_lane_frames", 0) + 1
            GTASelfDriveEnv._count_stale(self, "road")     # works on test stubs too
            return LANE_OBS_NONE
        self._stale_run = 0
        pred = detector(img)
        self._lane_pred = pred
        return tuple(float(v) for v in pred) + (1.0,)

    def _count_stale(self, which: str) -> None:
        """Consecutive steps without a fresh camera frame. With ``abort_on_stale_camera``
        (teacher_drive sets it) a long run of them raises CameraStalled: on 2026-12-13 the
        game sat on its pause menu, still running its scripts but no longer rendering, and
        a whole evaluation was driven on one frozen image."""
        self._stale_run = getattr(self, "_stale_run", 0) + 1
        if getattr(self, "abort_on_stale_camera", False) and self._stale_run > STALE_CAMERA_ABORT_STEPS:
            raise CameraStalled(f"no fresh {which} camera frame for {self._stale_run} steps: "
                                f"the game is paused or not rendering")

    def _see_light(self, frame: Optional[PerceptionFrame] = None) -> tuple[float, ...]:
        """Light features from the colour camera + detector (LIGHT_OBS_NONE without one).

        A camera frame older than LIGHT_FRAME_MAX_AGE_MS (game paused, plugin not
        loaded) reads as "nothing seen" and is counted in ``_stale_light_frames``.
        """
        detector, rgb = getattr(self, "light_detector", None), getattr(self, "rgb_reader", None)
        self._light_probs = None
        if detector is None or rgb is None:
            return LIGHT_OBS_NONE
        try:
            img, _, unix_ms = rgb.get_latest_frame()
        except RuntimeError:
            img, unix_ms = None, 0
        speed = float(getattr(frame, "speed", None) or 0.0)
        memory = getattr(self, "_light_memory", None)
        if memory is None:
            memory = self._light_memory = LightMemory()
        if img is None or not unix_ms or abs(time.time() * 1000.0 - unix_ms) > LIGHT_FRAME_MAX_AGE_MS:
            self._stale_light_frames = getattr(self, "_stale_light_frames", 0) + 1
            GTASelfDriveEnv._count_stale(self, "colour")
            return memory.update(None, float("nan"), speed)
        self._stale_run = 0
        probs, dist_m = detector(img)
        junction = getattr(self, "junction_detector", None)
        if junction is not None:
            dist_m = GTASelfDriveEnv._junction_distance(self, junction, dist_m, speed)
        self._light_probs = (probs, dist_m)
        return memory.update(probs, dist_m, speed)

    def _junction_distance(self, junction, fallback_m: float, speed: float = 0.0) -> float:
        """Road-camera distance to the next light; ``fallback_m`` without a fresh road frame."""
        try:
            img, _, unix_ms = self.road_reader.get_latest_frame()
        except (RuntimeError, AttributeError):
            return fallback_m
        if img is None or not unix_ms or abs(time.time() * 1000.0 - unix_ms) > LIGHT_FRAME_MAX_AGE_MS:
            return fallback_m
        if getattr(junction, "motion", False):      # two-frame model: frame time + speed
            return junction(img, float(unix_ms), speed)
        return junction(img)

    def _waiting_at_light(self, frame: PerceptionFrame) -> bool:
        """Standing before a red / amber light: waiting there is not being stuck.

        A GTA signal stays red for up to ~23 s of its 32.8 s cycle, longer than
        the 15 s stuck cut-off. Once it turns green the 15 s count starts again.
        """
        light, lights = getattr(self, "_light", None), frame.traffic_lights
        if light is None or not lights.available:
            return False
        group, ahead_m = light
        phase = lights.ns if group == 1 else lights.we
        return phase not in (None, 0) and 0.0 < ahead_m <= LIGHT_WAIT_ZONE_M

    def _teacher(self, frame: PerceptionFrame) -> Optional[int]:
        """Lane-keeping teacher's steering direction for this frame (None = no path to follow).

        Pure pursuit toward the guide path (see :meth:`_set_guide`) ``LOOKAHEAD_S``
        ahead. There is no heading-error cut-off: half-way round a junction the
        car can be 50-60 degrees off its new road, and giving up there drove it
        straight off the road (freeroam, 2026-11-23).
        """
        self._teacher_aim_deg = 0.0       # angle to the pursuit aim point, + = left
        # Same aim relative to the PATH's direction (aim - heading error): how much
        # the road itself bends ahead. A heading error alone does not make a corner.
        self._teacher_road_aim_deg = 0.0
        guide, road_map = getattr(self, "_guide", None), getattr(self, "road_map", None)
        if guide is None or road_map is None or not frame.position:
            target = getattr(self, "_lane_target_left", None)
            if frame.road is None or target is None:
                return None
            return lane_keep_steer(frame.road.left - target, frame.road.dir_err_deg, frame.speed or 0.0,
                                   getattr(self, "_yaw_rate_dps", 0.0), getattr(self, "_turn_ahead_deg", 0.0))
        lane, target = guide
        px, py = _xy(frame.position)
        fx, fy = frame.forward
        ahead = max(max(frame.speed or 0.0, teacher_mod.MIN_LOOKAHEAD_SPEED_MPS) * teacher_mod.LOOKAHEAD_S,
                    teacher_mod.MIN_PURSUIT_AHEAD_M)
        aim_x, aim_y = road_map.lane_point_ahead(lane, px, py, ahead, target)
        # heading error vs the path: + = car turned clockwise of it (as dir_err_deg)
        heading_err = -_bearing_deg(lane.travel_x, lane.travel_y, fx, fy)
        self._teacher_road_aim_deg = _bearing_deg(fx, fy, aim_x - px, aim_y - py) - heading_err
        if self._teacher_road_aim_deg < -teacher_mod.RIGHT_TURN_AIM_DEG:
            # Right turn: swing wide so the right wheels clear the corner kerb.
            aim_x, aim_y = road_map.lane_point_ahead(lane, px, py, ahead,
                                                     target + teacher_mod.RIGHT_TURN_LEFT_M)
        self._teacher_aim_deg = _bearing_deg(fx, fy, aim_x - px, aim_y - py)
        yaw = getattr(self, "_yaw_rate_dps", 0.0)
        # how far the aim sits sideways and ahead: the teacher sizes its steering by them
        self._teacher_lateral_m = teacher_mod.aim_lateral(px, py, fx, fy, aim_x, aim_y, yaw)
        self._teacher_aim_m = math.hypot(aim_x - px, aim_y - py)
        return teacher_mod.pursuit_steer(px, py, fx, fy, aim_x, aim_y, yaw)

    def _set_guide(self, road_map: NaviMap, lane: Optional[LanePosition], px: float, py: float,
                   frame: PerceptionFrame) -> None:
        """The path the teacher and the aim features follow, and the aim features.

        1. A mapped lane of the car's own direction: its lane centre.
        2. A link with no lane our way (the map reads it one-way the other way,
           often wrongly - dual carriageways): its centre line, to stay on the road.
        3. No link matched (junction interiors, map gaps): the last guide, for up
           to GUIDE_HOLD_FRAMES frames. Its geometry is still valid nearby.
        """
        if lane is not None and lane.lane_centres:
            guide = (lane, self._lane_target_left + teacher_mod.LANE_AIM_LEFT_M)
        elif lane is not None:
            guide = (lane, 0.0)
        else:
            last = getattr(self, "_guide", None)
            age = getattr(self, "_guide_age", 0) + 1
            guide = last if last is not None and age <= GUIDE_HOLD_FRAMES else None
            self._guide_age = age
        if lane is not None:
            self._guide_age = 0
        self._guide = guide
        if guide is None:
            return
        g_lane, g_target = guide
        fx, fy = frame.forward
        self._aim_deg = tuple(
            _bearing_deg(fx, fy, ax - px, ay - py)
            for ax, ay in (road_map.lane_point_ahead(g_lane, px, py, metres, g_target)
                           for metres in AIM_DISTANCES_M))

    def _update_yaw_rate(self, frame: PerceptionFrame) -> None:
        """Turning rate (deg/s, + = left) from the heading change since the last frame."""
        fx, fy = frame.forward
        ts = getattr(frame, "timestamp_ms", None)
        prev = getattr(self, "_prev_heading", None)
        self._yaw_rate_dps = 0.0
        if prev is not None and ts and prev[2]:
            dt = (ts - prev[2]) / 1000.0
            if 0.0 < dt <= YAW_RATE_MAX_GAP_S:
                px, py = prev[0], prev[1]
                ccw = math.degrees(math.atan2(px * fy - py * fx, px * fx + py * fy))
                self._yaw_rate_dps = ccw / dt
        self._prev_heading = (fx, fy, ts)

    def _apply_road_map(self, frame: PerceptionFrame) -> PerceptionFrame:
        """Re-express the road frame relative to the direction the car is driving.

        The 03D3 node heading is fixed per road, so on a two-way road the "other"
        direction reads as wrong-way with left and right swapped. With the game's
        link data the lane offset, heading error, lane targets, road edges and
        traffic-light link all follow the actual travel direction.
        """
        self._update_yaw_rate(frame)
        previous = getattr(self, "_lane", None)
        self._lane = None
        self._lane_target_left = None
        self._light = None
        self._turn_ahead_deg = 0.0
        self._aim_deg = (0.0,) * len(AIM_DISTANCES_M)
        road_map = getattr(self, "road_map", None)
        if road_map is None or not frame.position:
            return frame
        px, py = _xy(frame.position)
        lane = road_map.locate(px, py, frame.forward[0], frame.forward[1],
                               prefer=previous.link if previous is not None else None)
        if lane is None:
            self._set_guide(road_map, None, px, py, frame)
            return frame
        self._lane = lane
        self._turn_ahead_deg = road_map.turn_ahead(lane, px, py, TURN_AHEAD_M)
        if lane.lane_centres:
            self._lane_target_left = min(lane.lane_centres, key=lambda c: abs(c - lane.left_m))
        self._set_guide(road_map, lane, px, py, frame)
        # First light on the path ahead (up to LIGHT_SEARCH_M), only when heading
        # into its junction. The old lookup saw a light only on this link or the
        # link 10 m ahead: too late to brake from 14 m/s (needs ~33 m).
        self._light = road_map.light_ahead(lane, px, py, LIGHT_SEARCH_M)
        road = RoadFrame(
            node_x=lane.link.x, node_y=lane.link.y,
            node_angle_rad=math.atan2(lane.travel_x, lane.travel_y),
            front=-lane.ahead_m, left=lane.left_m, dir_err_deg=lane.dir_err_deg,
        )
        return dataclasses.replace(frame, road=road)

    def _target_speed(self) -> float:
        return target_speed(getattr(self, "_turn_ahead_deg", 0.0))

    def _road_edges(self) -> tuple[float, float]:
        lane = getattr(self, "_lane", None)
        if lane is not None:
            return lane.right_edge_m, lane.left_edge_m
        return -ROAD_HALF_WIDTH_M, ROAD_HALF_WIDTH_M

    def _wheel_surface_names(self, frame: Optional[PerceptionFrame]) -> list[str]:
        names = getattr(self, "surface_names", None)
        surfaces = getattr(frame, "wheel_surfaces", None) if frame is not None else None
        if not names or not surfaces:
            return []
        return [names[s] for s in surfaces if 0 <= s < len(names)]

    def _surface_kind(self, frame: Optional[PerceptionFrame]) -> Optional[str]:
        """ROAD, SIDEWALK or OFFROAD from the wheels on the ground, or None if unknown."""
        kinds = [classify_surface(n) for n in self._wheel_surface_names(frame)]
        off = [k for k in kinds if k in (OFFROAD, SIDEWALK)]
        if len(off) >= OFFROAD_WHEELS:
            return SIDEWALK if off.count(SIDEWALK) > off.count(OFFROAD) else OFFROAD
        if kinds.count(ROAD) >= 2:
            return ROAD
        return None

    def _surface_name(self, frame: Optional[PerceptionFrame]) -> str:
        return ",".join(self._wheel_surface_names(frame))

    def _is_offroad(self, road: RoadFrame, frame: Optional[PerceptionFrame] = None) -> bool:
        kind = self._surface_kind(frame)
        if kind in (OFFROAD, SIDEWALK):
            return True
        margin = ON_TARMAC_MARGIN_M if kind == ROAD else OFFROAD_MARGIN_M
        right_edge, left_edge = self._road_edges()
        return road.left < right_edge - margin or road.left > left_edge + margin

    def _reward(self, frame: PerceptionFrame, action_idx: int | None = None,
                barrier_hit: bool = False, progress_m: float = 0.0,
                route_displacement: float = 0.0,
                teacher_steer: Optional[int] = None) -> tuple[float, dict[str, float]]:
        """Exploit-proof reward formulation.

        Design principles:
        1. Route displacement is the PRIMARY positive reward.
        2. Lane position and heading are small shaping terms, never outweighing progress.
        3. No forward reward on failed frontal rays (0.5), blocked rays (0.0), or when stationary.
        4. Strong terminal collision and off-road penalties dominate positive rewards.
        5. Reverse and spin penalties prevent farming rewards.
        """
        terms: dict[str, float] = {
            "traffic_light": 0.0,
            "barrier_hit": self.config["barrier_penalty"] if barrier_hit else 0.0,
        }
        throttle = 0.35 if action_idx is None else self.ACTIONS[action_idx][0]
        steer = 0.0 if action_idx is None else self.ACTIONS[action_idx][1]
        # Progress stops paying more above the target speed: with the overspeed
        # penalty capped, uncapped progress pay made 20 m/s worth ~3x what the
        # penalty took (65% of steps over target, 2026-11-23 run 27).
        speed_factor = 1.0
        if frame.speed is not None and frame.speed > 0.0:
            speed_factor = min(1.0, self._target_speed() / frame.speed)
        # Progress scales with distance (~speed), so speed_factor alone only
        # flattens its pay above the target; squared, pay per step falls instead,
        # and flat-out driving (24 m/s on a 14 m/s straight) nets a loss.
        progress_factor = speed_factor ** 2
        # Below the target speed the per-step bonuses shrink in proportion, so they
        # pay per metre driven rather than per second: crawling earned the same
        # lane bonus per step (run 32 slowed to ~9 m/s on 14 m/s straights).
        pace_factor = 1.0
        if frame.speed is not None:
            target = self._target_speed()
            pace_factor = min(1.0, max(0.0, frame.speed) / target) if target > 0 else 1.0

        # ── LiDAR frontal clearance (8-ray layout: index 3 = 0° front) ──
        front_near_clear = True   # <12m band
        front_far_clear = True    # <40m band
        front_sensor_failed = False
        if frame.rays and len(frame.rays) >= 4:
            front_ray = frame.rays[3]
            front_near_clear = bool(front_ray[0] == 1.0)
            front_far_clear = bool(front_ray[1] == 1.0)
            front_sensor_failed = bool(front_ray[0] == 0.5 or front_ray[1] == 0.5)

        road = frame.road
        lane = getattr(self, "_lane", None)
        lane_score = 1.0      # scales progress; 1 when there is no lane to measure against
        if road is not None:
            if lane is not None:
                in_lane = bool(lane.lane_centres) and min(
                    abs(road.left - c) for c in lane.lane_centres) <= LANE_WIDTH_M / 2
                opposite = lane.wrong_way or (lane.two_way and road.left > 1.0)
            else:
                in_lane = road.left < -1.0
                opposite = road.left > 1.0
            terms["left_lane"] = self.config["left_lane"] if opposite else 0.0

            if action_idx is not None:
                target_lane_offset = getattr(self, "_lane_target_left", None)
                if target_lane_offset is None:
                    target_lane_offset = -RIGHT_LANE_CENTRE_M
                signed_err = road.left - target_lane_offset
                offset_err = abs(signed_err)
                lane_score = max(0.0, 1.0 - (offset_err / 1.8))
                # Lane centring: +1 on the lane centre, 0 at LANE_CENTRE_TOL_M off,
                # negative beyond. The old flat "in lane" bonus paid the same 0.2 m
                # from the kerb, so drifting right cost nothing until the car
                # mounted the pavement (85% of episode ends, 2026-11-23 log).
                centring = max(-1.0, 1.0 - (offset_err / LANE_CENTRE_TOL_M) ** 2)
                terms["lane_centre"] = (self.config["lane_centre"] * centring
                                        if in_lane and not opposite else 0.0)
                # Moving further from the lane centre once already off it. Steering
                # acts ~2 steps late, so this asks for the correction early.
                prev_left = getattr(self, "_prev_lane_left", None)
                if prev_left is not None and offset_err > LANE_DRIFT_DEADBAND_M:
                    rate = road.left - prev_left
                    outward = rate if signed_err > 0 else -rate
                    if 0.0 < outward < 1.0:      # a larger jump is a lane/link switch
                        terms["lane_drift"] = self.config["lane_drift_penalty"] * outward
                self._prev_lane_left = road.left

                heading_err = abs(road.dir_err_deg)
                cos_align = math.cos(math.radians(heading_err))
                terms["heading_alignment"] = self.config["heading_alignment"] * max(0.0, cos_align)

                # Forward progress: no reward on failed rays, blocked rays, or while stationary
                if front_sensor_failed or not front_near_clear or throttle <= 0 or progress_m <= 0.0:
                    terms["forward_progress"] = 0.0
                    if not front_near_clear and not front_sensor_failed and throttle > 0:
                        terms["obstacle_ahead"] = self.config["obstacle_ahead_penalty"]
                else:
                    if not front_far_clear:
                        terms["forward_progress"] = (0.25 * self.config["forward_progress"]
                                                     * max(0.0, progress_m) * progress_factor)
                    else:
                        terms["forward_progress"] = (self.config["forward_progress"] * max(0.0, progress_m)
                                                     * (0.5 + 0.5 * lane_score) * progress_factor)
                        if lane_score > 0.5 and cos_align > 0.6:
                            terms["lane_cruising"] = self.config["lane_cruising_bonus"] * lane_score

                # Lane-keeping is paid for driving in the lane, not for parking
                # in it: otherwise stopping behind a car would farm +2 per step.
                if progress_m <= 0.05:
                    for key in ("lane_centre", "heading_alignment"):
                        terms[key] = min(0.0, terms.get(key, 0.0))

                # Barrier proximity warning
                right_edge, left_edge = self._road_edges()
                dist_right = max(0.0, road.left - right_edge)
                dist_left = max(0.0, left_edge - road.left)
                if dist_right < 2.0 or dist_left < 2.0:
                    edge_prox = max(max(0.0, (2.0 - dist_right) / 2.0), max(0.0, (2.0 - dist_left) / 2.0))
                    terms["barrier_warning"] = self.config["barrier_warning"] * edge_prox

                if self._is_offroad(road, frame):
                    terms["offroad"] = self.config["offroad_penalty"]

            # Traffic lights: the link's own signal group, timed from the game clock.
            # Amber stops the AI too (gta_sa.exe 0x49d641), so it counts as stop here.
            lights = frame.traffic_lights
            light = getattr(self, "_light", None)
            if action_idx is not None and lights.available and light is not None:
                group, ahead_m = light
                phase = lights.ns if group == 1 else lights.we
                if phase != 0 and 0.0 < ahead_m <= LIGHT_STOP_ZONE_M:
                    terms["traffic_light"] = (
                        self.config["traffic_light"] if throttle == 0.0 else -1.5
                    )
        else:
            terms["left_lane"] = 0.0
            if action_idx is not None:
                terms["offroad"] = self.config["offroad_penalty"]

        # Anti-loafing & steering discipline (when action_idx is not None)
        if action_idx is not None:
            stopped_at_signal = terms.get("traffic_light", 0.0) > 0.0
            # Waiting behind a car or for a pedestrian is the behaviour we want.
            path_blocked = (
                (not front_near_clear and not front_sensor_failed)
                or _in_path(frame.nearest_car, 12.0, 2.5)
                or _in_path(frame.nearest_ped, 15.0, 3.0)
            )
            # Standing means the car is (nearly) not moving, not that the gas is
            # released: penalising coasting taught v1 to never lift off.
            speed = frame.speed
            idle = speed < IDLE_SPEED_MPS if speed is not None else throttle == 0.0
            if idle and not stopped_at_signal and not path_blocked:
                terms["standing"] = self.config["standing_penalty"]
            if throttle < 0:
                terms["reverse_penalty"] = self.config.get("reverse_penalty", -0.5)
            obstacle_factor = 0.5 if not front_near_clear else 1.0
            # Spinning = steering without moving. (Low forward progress is not
            # enough: in a bend the front ray sees the outer wall.)
            spinning = (speed < SPIN_SPEED_MPS if speed is not None
                        else terms.get("forward_progress", 0.0) < 0.2)
            if abs(steer) > 0.4 and spinning:
                terms["spin_penalty"] = self.config["spin_penalty"] * obstacle_factor
            # Too fast for the road ahead: the target drops before bends. Not
            # capped: a -2 cap let the car take the East Beach bend at 20 m/s
            # (target 7) for -2 per step and run wide (2026-11-23 run 28).
            if speed is not None:
                over = speed - self._target_speed()
                if over > 0:
                    terms["overspeed"] = self.config["overspeed_penalty"] * over
            steer_delta = abs(steer - self._prev_steer)
            if steer_delta > 0.4:
                terms["steer_jerk"] = self.config["steer_jerk_penalty"] * steer_delta * obstacle_factor
            self._prev_steer = steer

        # Damage
        health = frame.car_health
        terms["damage"] = self.config["damage"] if health and health.damaged and not self._last_damage else 0.0
        self._last_damage = bool(health and health.damaged)

        # Collision & proximity penalties. "Near" only counts traffic in our own
        # path: passing a parked or oncoming car in the next lane is correct
        # driving. Contact counts from any direction.
        car = frame.nearest_car
        terms["near_car"] = 0.0
        if car and 0 < car.range < 3 and _in_path(car, 3.0, 2.5):
            terms["near_car"] = self.config["near_car"]
        if car and 0 < car.range <= 1.8:
            terms["hit_car"] = self.config["hit_car_penalty"]

        ped = frame.nearest_ped
        terms["near_ped"] = 0.0
        if ped and 0 < ped.range < 4 and _in_path(ped, 4.0, 3.0):
            terms["near_ped"] = self.config["near_ped"]
        if ped and 0 < ped.range <= 1.5:
            terms["hit_ped"] = self.config["hit_ped_penalty"]

        # Wrong way penalty
        if action_idx is not None and self._check_wrong_way(frame):
            terms["wrong_way"] = self.config.get("wrong_way_penalty", -3.0)

        # Route completion bonus
        if self._route_completed:
            terms["route_completion"] = self.config.get("route_completion_bonus", 15.0)

        # Per-step driving bonuses shrink above the target speed like progress
        # does. Ungated they summed to ~+1.8 per step, so flat-out straight driving
        # (24 m/s, overspeed -2.6) still netted +1.5 and the policy collapsed onto
        # it (2026-11-23 run 29). Penalties are never scaled down.
        # Below the target they shrink with pace_factor (pay per metre, not per second).
        if teacher_steer is not None and action_idx is not None and progress_m > 0.05:
            own = (steer > 0) - (steer < 0)
            if own == teacher_steer:
                terms["teacher_steer"] = self.config["teacher_steer"]
            elif own == -teacher_steer and own != 0:
                terms["teacher_steer"] = -self.config["teacher_steer"]
            else:
                terms["teacher_steer"] = 0.0
        for key in ("lane_centre", "lane_cruising", "heading_alignment", "teacher_steer"):
            if terms.get(key, 0.0) > 0.0:
                terms[key] *= speed_factor * pace_factor

        # Route displacement is primary positive reward, worth less off the lane centre
        if route_displacement > 0.0 and not front_sensor_failed and front_near_clear and throttle > 0:
            terms["route_progress"] = (self.config["forward_progress"] * route_displacement
                                       * (0.5 + 0.5 * lane_score) * progress_factor)
        else:
            terms["route_progress"] = 0.0

        return sum(terms.values()), terms

    def set_scenario(self, scenario: Scenario | int | str) -> None:
        """Set the active driving scenario."""
        if not isinstance(scenario, Scenario):
            scenario = get_scenario(scenario)
        self._current_scenario = scenario
        self.set_route_waypoints(list(scenario.waypoints))

    def set_route_waypoints(self, waypoints: list[tuple[float, float]]) -> None:
        """Set the route waypoints for this episode."""
        self._route_waypoints = [tuple(wp) for wp in waypoints]
        self._current_waypoint_idx = 1 if len(self._route_waypoints) > 1 else 0
        self._route_progress = 0.0
        self._route_completed = False

    def _compute_route_progress(self, frame: PerceptionFrame) -> float:
        """Compute cumulative progress along the route polyline in meters."""
        if not self._route_waypoints or len(self._route_waypoints) < 2:
            return 0.0
        if not frame.position:
            return 0.0

        pos = frame.position
        px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
        py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)

        k = self._current_waypoint_idx
        if k >= len(self._route_waypoints):
            self._route_completed = True
            return self._route_progress

        target_wp = self._route_waypoints[k]
        prev_wp = self._route_waypoints[k - 1]

        seg_dx = target_wp[0] - prev_wp[0]
        seg_dy = target_wp[1] - prev_wp[1]
        seg_len = math.hypot(seg_dx, seg_dy)

        if seg_len < 1e-3:
            return self._route_progress

        dx_target = target_wp[0] - px
        dy_target = target_wp[1] - py
        dist_to_target = math.hypot(dx_target, dy_target)

        # Perpendicular distance from route segment
        perp_dist = abs((px - prev_wp[0]) * -seg_dy + (py - prev_wp[1]) * seg_dx) / seg_len
        proj = ((px - prev_wp[0]) * seg_dx + (py - prev_wp[1]) * seg_dy) / seg_len

        # If car is not within 25m of this route segment, it is driving on another road.
        # Do NOT advance waypoints and do NOT complete the route!
        if perp_dist > 25.0 or proj < -20.0 or proj > (seg_len + 25.0):
            return self._route_progress

        if (dist_to_target < 7.0 or proj >= seg_len) and perp_dist <= 20.0:
            self._current_waypoint_idx += 1
            if self._current_waypoint_idx >= len(self._route_waypoints):
                self._route_completed = True

        completed_dist = 0.0
        for i in range(min(k, len(self._route_waypoints) - 1)):
            dx = self._route_waypoints[i + 1][0] - self._route_waypoints[i][0]
            dy = self._route_waypoints[i + 1][1] - self._route_waypoints[i][1]
            completed_dist += math.hypot(dx, dy)

        current_progress = completed_dist + max(0.0, min(proj, seg_len))
        return current_progress

    def _check_wrong_way(self, frame: PerceptionFrame) -> bool:
        """Check if vehicle is driving opposite to the current route segment direction."""
        if self._route_waypoints and len(self._route_waypoints) >= 2 and frame.position:
            pos = frame.position
            px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
            py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)
            k = min(max(1, self._current_waypoint_idx), len(self._route_waypoints) - 1)
            prev_wp = self._route_waypoints[k - 1]
            curr_wp = self._route_waypoints[k]
            seg_dx = curr_wp[0] - prev_wp[0]
            seg_dy = curr_wp[1] - prev_wp[1]
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len > 1e-3:
                perp_dist = abs((px - prev_wp[0]) * -seg_dy + (py - prev_wp[1]) * seg_dx) / seg_len
                if perp_dist <= 25.0:
                    route_dir = (seg_dx / seg_len, seg_dy / seg_len)
                    vehicle_dir = frame.forward
                    dot = route_dir[0] * vehicle_dir[0] + route_dir[1] * vehicle_dir[1]
                    return dot < -0.5

        lane = getattr(self, "_lane", None)
        if lane is not None:
            return lane.wrong_way
        if frame.road is not None:
            return abs(frame.road.dir_err_deg) > 135.0
        return False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        spawn = options.get("spawn") if options else None
        if spawn is not None:
            # A road-map spawn (light_spawns.LightSpawn): a one-off scenario facing it.
            heading = (math.degrees(math.atan2(-(spawn.nx - spawn.x), spawn.ny - spawn.y)) + 360.0) % 360.0
            scenario_idx = None
            scenario = Scenario(id=SPAWN_SCENARIO_ID, name="light_spawn", spawn_x=spawn.x, spawn_y=spawn.y,
                                spawn_z=spawn.z, spawn_heading=heading,
                                waypoints=((spawn.x, spawn.y), (spawn.nx, spawn.ny)),
                                description="approach to a traffic-light junction")
        elif options and "scenario" in options:
            scenario_idx = int(options["scenario"])
        else:
            # Rotate so the policy does not overfit one 200 m road.
            cursor = getattr(self, "_scenario_cursor", 0)
            scenario_idx = TRAINING_SCENARIO_IDS[cursor % len(TRAINING_SCENARIO_IDS)]
            self._scenario_cursor = cursor + 1

        if spawn is None:
            scenario = get_scenario(scenario_idx)
        self.set_scenario(scenario)
        self._light_memory = LightMemory()          # nothing seen yet this episode
        if getattr(self, "junction_detector", None) is not None and hasattr(self.junction_detector, "reset"):
            self.junction_detector.reset()          # no frame pairs across episodes
        self._prev_step_pos = self._step_pos = None

        # Reset handshake: signal reset to game
        self._reset_requested = True
        self._reset_acknowledged = False
        self._episode_terminated = False
        self._termination_reason = ""
        self._offroad_cause = ""

        # Send stop command and request scenario reset
        self.transport.send(0.0, 0.0)
        if spawn is not None:
            self.transport.request_spawn(spawn.x, spawn.y, spawn.z, spawn.nx, spawn.ny)
        elif hasattr(self.transport, "request_reset"):
            self.transport.request_reset(scenario.id)

        deadline = time.monotonic() + 5.0
        while hasattr(self.transport, "is_reset_pending") and time.monotonic() < deadline:
            if not self.transport.is_reset_pending():
                self._reset_acknowledged = True
                break
            time.sleep(0.01)

        # Frames emitted before the teleport still show the car where the last
        # episode ended; scoring from one of those starts the episode off-road.
        deadline = time.monotonic() + 5.0
        frame = self._read_frame()
        reset_verified = self._near_spawn(frame, scenario)
        while not reset_verified and time.monotonic() < deadline:
            time.sleep(0.01)
            frame = self._read_frame()
            reset_verified = self._near_spawn(frame, scenario)
        if hasattr(self.transport, "clear_barrier"):
            self.transport.clear_barrier()

        if frame.position:
            pos = frame.position
            px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
            py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)
            self._last_position = (px, py)
        else:
            self._last_position = None

        self._last_damage = False
        self._prev_steer = 0.0
        self._stuck_anchor = self._last_position
        self._stuck_route_progress = 0.0
        self._stuck_time = time.monotonic()
        self._episode_return = 0.0
        self._episode_steps = 0
        self._trace = collections.deque(maxlen=EPISODE_TRACE_STEPS)
        self._prev_lane_left = None

        # Reset route progress
        self._route_progress = 0.0
        self._route_completed = False
        self._reset_requested = False

        self._lane = None  # the previous episode's link must not bias the new spawn
        self._prev_heading = None
        self._guide = None
        frame = self._apply_road_map(frame)
        self._mapped_frame = frame
        self._teacher_dir = self._teacher(frame)
        obs = self._observation(frame, after_perception=False)
        info = {
            "scenario": scenario.id,
            "scenario_name": scenario.name,
            "reset_verified": reset_verified,
            "traffic_light_sensor": "unavailable",
        }
        return obs, info

    @staticmethod
    def _near_spawn(frame: PerceptionFrame, scenario: Scenario) -> bool:
        if not frame.position:
            return False
        pos = frame.position
        px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
        py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)
        return math.hypot(px - scenario.spawn_x, py - scenario.spawn_y) <= RESET_TOLERANCE_M

    def _remember_position(self, frame: PerceptionFrame) -> None:
        """Keep the last two step positions. Until 2026-12-22 only the current one was kept, so
        _rolling_forward compared it with itself, always said "forwards", and a held brake
        reversed the stopped car (up to 13 m/s, on to the kerb)."""
        self._prev_step_pos = getattr(self, "_step_pos", None)
        self._step_pos = _xy(frame.position) if frame.position else None

    def _rolling_forward(self) -> bool:
        """True while the car moves forwards faster than NO_REVERSE_SPEED_MPS.

        Direction comes from the displacement since the previous step along the car's
        forward vector (perception reports speed without a sign).
        """
        frame = getattr(self, "_last_frame", None)
        if frame is None or (frame.speed or 0.0) < NO_REVERSE_SPEED_MPS:
            return False
        prev = getattr(self, "_prev_step_pos", None)
        if prev is None or not frame.position or not getattr(frame, "forward", None):
            return True
        x, y = _xy(frame.position)
        return (x - prev[0]) * frame.forward[0] + (y - prev[1]) * frame.forward[1] >= 0.0

    def step(self, action, pedal: float | None = None):
        """``pedal``: throttle / brake value to send instead of the action's own (drive_smoother)."""
        if not self.action_space.contains(action):
            raise ValueError("action outside discrete action space")
        throttle, steer = self.ACTIONS[int(action)]
        if pedal is not None:
            throttle = float(pedal)
        if throttle < 0.0 and not self._rolling_forward():
            throttle = 0.0      # brake, never reverse: GTA's brake key reverses a stopped car
        previous_sequence = self._last_frame.sequence if self._last_frame else -1
        previous_tick = self._last_frame.tick if self._last_frame else -1

        command_time = time.monotonic()
        sequence = self.transport.send(throttle, steer)
        wait_ack = getattr(self.transport, "wait_ack", None)
        acknowledged = wait_ack(sequence) if wait_ack is not None else False
        status, ack = self.transport.status()
        if wait_ack is None:
            acknowledged = ack == sequence
        if not acknowledged:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not acknowledged:
                time.sleep(0.01)
                status, ack = self.transport.status()
                acknowledged = ack == sequence
        if not acknowledged:
            raise ControlError(
                f"GTA did not acknowledge command {sequence} "
                f"(status={status}, ack={ack})"
            )
        ack_time = time.monotonic()

        ack_timestamp_ms = 0
        ack_tick = -1
        if hasattr(self.transport, "ack_timing"):
            _, ack, ack_timestamp_ms, ack_tick = self.transport.ack_timing()

        self._last_command_tick = sequence
        self._last_ack_tick = ack_tick if ack_tick >= 0 else ack

        # Accept perception frame only when it was emitted after command was acknowledged
        frame = self._read_frame()
        deadline = time.monotonic() + max(2.0, self.step_seconds * 10)
        while time.monotonic() < deadline:
            is_new = (frame.sequence > previous_sequence)
            is_after_ack = True
            raw_ts = getattr(frame, "timestamp_ms", 0)
            frame_ts = raw_ts if raw_ts is not None else 0
            frame_tick = getattr(frame, "tick", -1)
            frame_tick = frame_tick if frame_tick is not None else -1
            # Compare wall-clock stamps: both scripts take Date.now() in the same
            # CLEO Redux runtime, and the control script stores it modulo
            # 0xFFFFFFFF. Ticks are NOT comparable: each script counts its own
            # interval (control 20 ms, perception 50 ms), so a tick comparison
            # never passed and every step waited out the full deadline (~2 s).
            if ack_timestamp_ms > 0 and frame_ts > 0:
                diff = (int(frame_ts) % ACK_CLOCK_MODULUS - ack_timestamp_ms) % ACK_CLOCK_MODULUS
                is_after_ack = diff < ACK_CLOCK_MODULUS // 2
            if is_new and is_after_ack:
                break
            time.sleep(0.005)
            frame = self._read_frame()
        else:
            if frame.sequence <= previous_sequence:
                raise TimeoutError("perception frame did not advance after acknowledged action")

        frame = self._apply_road_map(frame)
        self._remember_position(frame)
        teacher_dir = getattr(self, "_teacher_dir", None)   # for the observation this action answered
        self._teacher_dir = self._teacher(frame)
        self._mapped_frame = frame
        self._last_perception_tick = frame_tick if frame_tick is not None else -1
        self._last_perception_timestamp_ms = frame_ts

        # Collision flag from transport
        barrier_hit = False
        try:
            if hasattr(self.transport, "barrier_hit"):
                barrier_hit = bool(self.transport.barrier_hit())
        except Exception:
            pass

        # Progress calculation with teleport guard
        progress_m = 0.0
        teleport_detected = False
        if frame.position:
            pos = frame.position
            px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
            py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)
            if self._last_position:
                dx = px - self._last_position[0]
                dy = py - self._last_position[1]
                step_dist = math.hypot(dx, dy)
                if step_dist > 15.0:
                    # Physically impossible step displacement -> teleport detected
                    teleport_detected = True
                    progress_m = 0.0
                elif frame.road:
                    progress_m = dx * math.sin(frame.road.node_angle_rad) + dy * math.cos(frame.road.node_angle_rad)
            self._last_position = (px, py)

        # Route displacement: never advance on teleport
        route_displacement = 0.0
        if not teleport_detected and self._route_waypoints and frame.position:
            curr_route_prog = self._compute_route_progress(frame)
            route_displacement = max(0.0, curr_route_prog - self._route_progress)
            self._route_progress = max(self._route_progress, curr_route_prog)

        reward, terms = self._reward(
            frame,
            int(action),
            barrier_hit=barrier_hit,
            progress_m=progress_m,
            route_displacement=route_displacement,
            teacher_steer=teacher_dir,
        )
        self._episode_return += reward
        self._episode_steps += 1

        # Unambiguous termination conditions
        terminated = False
        truncated = False
        self._termination_reason = ""

        # 1. Collision terminates
        collision_source = ""
        if barrier_hit:
            terminated = True
            self._termination_reason = "collision"
            collision_source = "impact"      # sudden speed loss (game-side detector)
        elif terms.get("hit_car") or terms.get("hit_ped"):
            terminated = True
            self._termination_reason = "collision"
            collision_source = "car" if terms.get("hit_car") else "pedestrian"
        elif frame.car_health and frame.car_health.damaged and not self._last_damage:
            terminated = True
            self._termination_reason = "collision"
            collision_source = "damage"

        # 2. Off-road terminates (vehicle departed drivable road corridor)
        if not terminated and frame.road is not None:
            if self._is_offroad(frame.road, frame):
                terminated = True
                self._termination_reason = "offroad"
                right_edge, left_edge = self._road_edges()
                self._offroad_cause = (f"{self._surface_kind(frame)} wheels {self._wheel_surface_names(frame)}, "
                                       f"left {frame.road.left:.1f} m, edges {right_edge:.1f}/{left_edge:.1f}")

        # 3. Route completion terminates
        if not terminated and self._route_completed:
            terminated = True
            self._termination_reason = "route_completed"

        # 4. Stuck cutoff (15 seconds without route progress or movement)
        if not terminated:
            if frame.position:
                pos = frame.position
                px = float(pos.get("x")) if isinstance(pos, dict) else float(pos.x)
                py = float(pos.get("y")) if isinstance(pos, dict) else float(pos.y)
                cur_xy = (px, py)
                if self._stuck_anchor is None:
                    self._stuck_anchor = cur_xy
                    self._stuck_time = time.monotonic()
                    self._stuck_route_progress = self._route_progress
                else:
                    dx = cur_xy[0] - self._stuck_anchor[0]
                    dy = cur_xy[1] - self._stuck_anchor[1]
                    if ((dx * dx + dy * dy) > 16.0 or (self._route_progress - self._stuck_route_progress) > 2.0
                            or self._waiting_at_light(frame)):
                        self._stuck_anchor = cur_xy
                        self._stuck_time = time.monotonic()
                        self._stuck_route_progress = self._route_progress
                    elif (time.monotonic() - self._stuck_time) >= 15.0:
                        truncated = True
                        self._termination_reason = "stuck"
                        self._stuck_anchor = None
                        self._stuck_time = time.monotonic()
                        self._stuck_route_progress = self._route_progress

        # Extract observation and pair camera with accepted perception frame
        obs = self._observation(frame, after_perception=True)

        status, ack = self.transport.status()
        if status == 2 and not barrier_hit:
            deadline = time.monotonic() + 0.25
            while time.monotonic() < deadline and status == 2:
                time.sleep(0.02)
                status, ack = self.transport.status()
            if status == 2:
                self.transport.send(throttle, steer)

        cam_frame_id = self._last_camera_frame_id if self.use_camera else None
        cam_ts = getattr(self, "_last_camera_timestamp_ms", None) if self.use_camera else None
        raw_percept_ts = getattr(frame, "timestamp_ms", 0)
        percept_ts = raw_percept_ts if raw_percept_ts is not None else 0
        info = {
            "reward_terms": terms,
            "command_sequence": sequence,
            "command_time": command_time,
            "command_tick": self._last_command_tick,
            "ack_sequence": ack,
            "ack_time": ack_time,
            "ack_timestamp_ms": ack_timestamp_ms,
            "ack_tick": self._last_ack_tick,
            "perception_sequence": frame.sequence,
            "perception_time": (percept_ts / 1000.0) if percept_ts else 0.0,
            "perception_timestamp_ms": percept_ts,
            "perception_tick": self._last_perception_tick,
            "camera_frame_id": cam_frame_id,
            "camera_time": (cam_ts / 1000.0) if cam_ts else None,
            "camera_timestamp_ms": cam_ts,
            "camera_to_perception_delta": self._camera_to_perception_delta,
            "traffic_light_sensor": "unavailable",
            "barrier_hit": barrier_hit,
            "route_progress_m": self._route_progress,
            "current_waypoint": self._current_waypoint_idx,
            "route_completed": self._route_completed,
            "termination_reason": self._termination_reason,
            "offroad_cause": getattr(self, "_offroad_cause", "") if self._termination_reason == "offroad" else "",
            "collision_source": collision_source,
            "speed_mps": frame.speed,
            "target_speed_mps": self._target_speed(),
            "turn_ahead_deg": getattr(self, "_turn_ahead_deg", 0.0),
            "surface": self._surface_name(frame),
            "is_success": (self._termination_reason == "route_completed"),
            # Lane-keeping teacher's steering (+1 right, 0, -1 left; None = no lane)
            # for the observation the action was chosen on, and the action's own.
            "teacher_steer": teacher_dir,
            "action_steer": int(np.sign(steer)),
        }

        self._record_trace(frame, int(action))
        if terminated or truncated:
            self._episode_terminated = True
            info["episode"] = {
                "r": float(self._episode_return),
                "l": self._episode_steps,
            }
            info["episode_end"] = self._episode_summary(frame, collision_source)

        return obs, reward, terminated, truncated, info

    def _record_trace(self, frame: PerceptionFrame, action: int) -> None:
        trace = getattr(self, "_trace", None)
        if trace is None:
            trace = self._trace = collections.deque(maxlen=EPISODE_TRACE_STEPS)
        x, y = _xy(frame.position) if frame.position else (float("nan"), float("nan"))
        trace.append([round(x, 2), round(y, 2),
                      round(frame.road.left, 2) if frame.road is not None else None,
                      round(frame.speed, 2) if frame.speed is not None else None,
                      action])

    def _episode_summary(self, frame: PerceptionFrame, collision_source: str) -> dict[str, Any]:
        """Where and why the episode ended, for the per-episode training log."""
        scenario = getattr(self, "_current_scenario", None)
        pos = frame.position or {}
        z = pos.get("z") if isinstance(pos, dict) else getattr(pos, "z", None)
        right_edge, left_edge = self._road_edges()
        road = frame.road
        lane = getattr(self, "_lane", None)
        side = ""
        if self._termination_reason == "offroad":
            kind = self._surface_kind(frame)
            if kind in (OFFROAD, SIDEWALK):
                side = f"surface:{kind}"
            elif road is not None:
                side = "right" if road.left < right_edge else ("left" if road.left > left_edge else "inside")
        x, y = _xy(pos) if pos else (None, None)
        return {
            "scenario": scenario.id if scenario else None,
            "scenario_name": scenario.name if scenario else None,
            "reason": self._termination_reason or "other",
            "detail": collision_source or side,
            "steps": self._episode_steps,
            "return": round(float(self._episode_return), 3),
            "route_progress_m": round(float(self._route_progress), 2),
            "x": x, "y": y, "z": z,
            "lane_offset_m": round(road.left, 3) if road is not None else None,
            "right_edge_m": round(right_edge, 3), "left_edge_m": round(left_edge, 3),
            "dir_err_deg": round(road.dir_err_deg, 2) if road is not None else None,
            "lanes": [lane.link.left_lanes, lane.link.right_lanes] if lane is not None else None,
            "speed_mps": frame.speed,
            "target_speed_mps": round(self._target_speed(), 2),
            "turn_ahead_deg": round(getattr(self, "_turn_ahead_deg", 0.0), 1),
            "surfaces": self._wheel_surface_names(frame),
            "wheel_surface_ids": list(frame.wheel_surfaces) if frame.wheel_surfaces else None,
            # last steps: [x, y, lane offset (m, + = left of road centre), speed, action]
            "trace": list(getattr(self, "_trace", [])),
        }

    def close(self):
        if getattr(self, "camera_reader", None) is not None:
            self.camera_reader.close()
        if getattr(self, "_perception_reader", None) is not None:
            self._perception_reader.close()
        if getattr(self, "transport", None) is not None:
            self.transport.stop()


# The recorder must see exactly what training sees: share the one implementation.
RoadObserver._apply_road_map = GTASelfDriveEnv._apply_road_map
RoadObserver._update_yaw_rate = GTASelfDriveEnv._update_yaw_rate
RoadObserver._set_guide = GTASelfDriveEnv._set_guide

"""Drive the training routes with the lane-keeping teacher, or collect DAgger data.

``--driver teacher``: the teacher (src/gta_sa/teacher.py) steers and a simple
speed controller holds the env's target speed. This measures whether the
teacher itself can finish the routes; episodes go to the usual episode log.

``--driver policy --model <zip>``: the trained policy drives (``--beta`` = share
of steps the teacher takes over instead). Every step is saved with the
teacher's action as its label, so behaviour cloning can learn what to do in the
states the policy really reaches (DAgger)::

    python -m src.gta_sa.teacher_drive --log "D:/games/GTA San Andreas/cleo_redux.log" \\
        --driver policy --model models/gta_sa_ppo_v3_latest.zip --episodes 30 --enabled

Takes control of the running game like training does (``--enabled`` required).
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import NamedTuple

# Worker threads sleep between two steps instead of spinning (read when numpy / torch load):
# the spinning took half a processor core away from the game (2026-12-22).
os.environ.setdefault("KMP_BLOCKTIME", "0")

import numpy as np

from . import teacher
from .drive_smoother import DriveSmoother, FalseRed, RedHold, red_speed_cap
from .lidar_gap import FAN_ANGLES_DEG, LidarGap
from .map_light import MapLightRule
from .policy_ensemble import PolicyEnsemble, brake_steer
from .light_guard import RED_ON, guard as light_guard
from .light_spawns import BAD_SPAWN_STEPS, add_bad_spawn, load_bad_spawns, without_bad
from .schema import LIGHT_DIST_NORM_M
from .schema import ACTIONS, KINEMATIC_FEATURE_NAMES, LIGHT_OBS_NONE, RAY_BLOCKED, LightMemory, compute_schema_fingerprint

NAMES = ("coast", "gentle", "cruise", "right", "left", "brake", "fwd-right", "fwd-left")
RED_MEMORY_I = KINEMATIC_FEATURE_NAMES.index("red_memory")
GREEN_MEMORY_I = KINEMATIC_FEATURE_NAMES.index("green_memory")
LIGHT_I = KINEMATIC_FEATURE_NAMES.index("light_red")        # first of the LIGHT_OBS_NONE inputs
FRONT_NEAR_I = KINEMATIC_FEATURE_NAMES.index("ray_0deg_12m")
DATASET_VERSION = 2
# Camera frames: "no light" only with no light link within this distance in any
# direction; nothing in the first steps after a reset (camera still swinging in).
NONE_CLEAR_M = 80.0
SKIP_AFTER_RESET_STEPS = 15


# While the aim point is this far off the nose the car is mid-corner: hold
# corner speed. The env's target speed jumps back up as soon as the bend leaves
# its 30 m look-ahead, and accelerating through the turn ran the car wide
# (East Beach, 2026-11-23).
CORNERING_AIM_DEG = 12.0
CORNERING_SPEED_MPS = 6.5
# The corner test uses the aim angle relative to the ROAD (env._teacher_road_aim_deg),
# and full lock is only for corner speeds. Relative to the car's nose, a 10-degree
# wobble on a straight looked like a corner: full lock at 15 m/s made the car
# fishtail off the road (freeroam, 2026-11-23).
FULL_LOCK_MAX_MPS = CORNERING_SPEED_MPS + 2.5
# Where the road ends ahead (dead end, end of the mapped network) stop this far short
# of it, braking at about this rate. Driving on into the wall was a crash (freeroam).
ROAD_END_STOP_M = 5.0
ROAD_END_DECEL_MPS2 = 3.0
ROAD_END_LOOK_M = 45.0
ROAD_END_HOLD_MPS = 1.5        # cap below this: stand on the brake
ROAD_END_HERE_M = 10.0         # standing this close to it: arrived (not waiting at a light further back)
# teacher standing this many steps (~2 s) at a road end: the episode ends as "road_end"
ROAD_END_STILL_STEPS = 24
# Traffic lights (the game's own phase for the light's signal group; the policy will
# have to see it). Stop LIGHT_STOP_BEFORE_M before the light point (the navi point at
# the stop line), braking on a LIGHT_DECEL curve; on amber, stop only if that needs no
# more than AMBER_MAX_DECEL, otherwise carry on through.
# v13 rule (2026-12-09, user request): drive on towards a red and stop ~3 m from the
# light, like a driver, instead of braking from 20 m out and holding 30 m back. The
# old far stop (6 m + 20 m brake zone + 30 m hold zone, 2026-11-25..29) was there
# because the chase camera lost the near light from view and its distance estimate
# was ~8 m off; the dash camera (v13) keeps the light in view up to the line.
# Recordings made under the old rule are relabelled with this one (bc_pretrain).
LIGHT_STOP_BEFORE_M = 3.0
LIGHT_DECEL_MPS2 = 3.0
AMBER_MAX_DECEL_MPS2 = 4.0
# Slow (below RED_HOLD_SPEED) this close to the stop point: wait there for green.
RED_HOLD_M = 6.0
RED_HOLD_SPEED_MPS = 2.0
# This close to the stop point at a red: brake until stopped.
RED_BRAKE_M = 2.0
# Once braking for a red (the stop needs at least the speed's braking distance plus
# this margin), never accelerate again: pulsing the gas on the braking curve taught
# a camera-only policy to roll on through (2026-11-29).
RED_NO_GAS_MARGIN_M = 8.0
# v15 (2026-12-13): approach a red slowly, still stopping at the line. A camera-only
# policy cannot judge the late full-speed braking curve (the road camera's junction
# distance is ~10 m off close in): in 28 of 32 of its red runs it had seen the red
# and rolled through at 3-10 m/s. Within RED_APPROACH_M of the stop point the speed
# is capped at RED_APPROACH_MPS (18 km/h, ~4 m to stop), so "red seen -> slow" is
# learnable and the final stop needs only a rough distance.
RED_APPROACH_M = 35.0
RED_APPROACH_MPS = 5.0
GREEN, AMBER, RED = 0, 1, 2


def light_phase(env, frame):
    """(phase, metres to the stop point) of the light ahead, or None."""
    light, lights = getattr(env, "_light", None), getattr(frame, "traffic_lights", None)
    if light is None or lights is None or not lights.available:
        return None
    group, ahead_m = light
    phase = lights.ns if group == 1 else lights.we
    if phase is None or ahead_m <= 0.0:
        return None
    return phase, ahead_m - LIGHT_STOP_BEFORE_M


# A held red stays held until ITS light changes or the car is this far from where it stopped.
HOLD_LEAVE_M = 3.0


def light_target_speed(env, frame) -> float:
    """Speed cap from the light ahead (inf when it does not ask for a stop)."""
    speed = frame.speed or 0.0
    state = light_phase(env, frame)
    cap = light_cap(state[0], state[1], speed) if state is not None else float("inf")
    position = getattr(frame, "position", None)
    if not position:
        return cap
    from .env import _xy
    here = _xy(position)
    if state is not None and state[0] != GREEN and cap == 0.0 and speed < RED_HOLD_SPEED_MPS:
        if getattr(env, "_red_hold", None) is None:
            env._red_hold = (env._light[0], here)
        return cap
    # Stopped with the nose on the line, the light counts as passed (distance 0) and the car
    # would set off at red. (Drives that SPAWN on the line at a red are not covered: those are
    # the simulator's 4 remaining held-out road red runs, 2026-12-22.)
    hold = getattr(env, "_red_hold", None)
    if hold is not None:
        lights = getattr(frame, "traffic_lights", None)
        phase = None if lights is None or not lights.available else (lights.ns if hold[0] == 1 else lights.we)
        if (phase in (RED, AMBER) and speed < RED_HOLD_SPEED_MPS
                and math.hypot(here[0] - hold[1][0], here[1] - hold[1][1]) < HOLD_LEAVE_M):
            return 0.0
        env._red_hold = None
    return cap


def light_cap(phase: int, stop_m: float, speed: float) -> float:
    """Speed cap for a light of ``phase`` whose stop point is ``stop_m`` ahead."""
    if phase == GREEN:
        return float("inf")
    if phase == AMBER and stop_m > 0.0 and speed * speed / (2.0 * stop_m) > AMBER_MAX_DECEL_MPS2:
        return float("inf")                     # too late to stop comfortably: go through
    if phase == AMBER and stop_m <= 0.0 and speed > 2.0:
        return float("inf")                     # already at the line, moving: clear it
    if stop_m < RED_HOLD_M and speed < RED_HOLD_SPEED_MPS:
        return 0.0                              # slow at the line: hold until green
    if stop_m < RED_BRAKE_M:
        return 0.0                              # at the stop point: brake
    profile = math.sqrt(2.0 * LIGHT_DECEL_MPS2 * max(0.0, stop_m))
    if phase == RED and stop_m < RED_APPROACH_M:
        profile = min(profile, RED_APPROACH_MPS)
    if stop_m < speed * speed / (2.0 * LIGHT_DECEL_MPS2) + RED_NO_GAS_MARGIN_M:
        return min(profile, max(0.0, speed - 0.1))   # braking for it: never accelerate again
    return profile
# Below this, full lock without throttle stalls the car mid-corner: creep on with
# gentle throttle and full lock (actions 8-9) instead.
CORNER_CREEP_MPS = 4.0
# coast + a steering correction: gentle throttle + half lock while at most this far over
# the target speed (there is no coast + half-lock action)
COAST_STEER_MARGIN_MPS = 1.0


# Below target by more than this: cruise throttle (0.65), else gentle (0.35). Was 4:
# up a ramp the gentle throttle cannot hold speed, and the car sagged 4 m/s under
# target before the teacher pressed on (user report 2026-12-09).
CRUISE_BELOW_MPS = 2.0


def speed_action(speed: float, target: float, aim_deg: float = 0.0) -> int:
    """Straight-ahead action that holds ``target`` speed: coast 0 / gentle 1 / cruise 2 / brake 5."""
    if abs(aim_deg) > CORNERING_AIM_DEG:
        target = min(target, CORNERING_SPEED_MPS)
    if target < 0.5:                       # stop (road end ahead): brake, then just wait;
        return 5 if speed > 0.5 else 0     # braking at a standstill would reverse
    if speed > target + 3.0:
        return 5
    if speed > target:
        return 0
    if speed < target - CRUISE_BELOW_MPS:
        return 2
    return 1


# Car ahead in our lane (traffic phase, user request 2026-12-09): stop behind the last
# car of a queue instead of at the light, and follow a moving one. ``front`` is the
# distance between the cars' centres, so FOLLOW_GAP_M (two half car lengths ~4.5 m +
# ~2.5 m of space) is where the teacher stops.
FOLLOW_GAP_M = 7.0
FOLLOW_TIME_GAP_S = 0.8
FOLLOW_LANE_HALF_M = 1.8           # |left| below this: in our lane
FOLLOW_LOOK_M = 45.0


def car_ahead_target_speed(frame) -> float:
    """Speed cap from the nearest car ahead in our lane (inf when there is none)."""
    car = getattr(frame, "nearest_car", None)
    if car is None or not (0.0 < car.front <= FOLLOW_LOOK_M) or abs(car.left) > FOLLOW_LANE_HALF_M:
        return float("inf")
    # plus a time gap (2026-12-21: a fixed 7 m was too short behind a car braking hard)
    gap = car.front - FOLLOW_GAP_M - FOLLOW_TIME_GAP_S * max(0.0, getattr(frame, "speed", 0.0) or 0.0)
    if gap <= 0.5:
        return 0.0
    return max(0.0, car.speed) + math.sqrt(2.0 * LIGHT_DECEL_MPS2 * gap)


# Pedestrians (traffic phase, user request 2026-12-13: never hit a pedestrian). One
# in our path: stop with PED_STOP_GAP_M between our centre and them. One right at the
# lane edge close ahead (may step out): slow to PED_CAUTION_MPS.
PED_STOP_GAP_M = 6.0
PED_PATH_HALF_M = 2.2
PED_EDGE_HALF_M = 3.2
PED_EDGE_LOOK_M = 15.0
PED_LOOK_M = 35.0
PED_CAUTION_MPS = 4.0


def pedestrian_target_speed(frame) -> float:
    """Speed cap from the nearest pedestrian ahead (inf when none matters)."""
    ped = getattr(frame, "nearest_ped", None)
    if ped is None or not (0.0 < ped.front <= PED_LOOK_M):
        return float("inf")
    if abs(ped.left) <= PED_PATH_HALF_M:
        gap = ped.front - PED_STOP_GAP_M
        return 0.0 if gap <= 0.5 else math.sqrt(2.0 * LIGHT_DECEL_MPS2 * gap)
    if abs(ped.left) <= PED_EDGE_HALF_M and ped.front <= PED_EDGE_LOOK_M:
        return PED_CAUTION_MPS
    return float("inf")


def road_end_speed(env, frame) -> float:
    """Speed cap before a dead end of the mapped road (inf = none); sets ``env._road_end_ahead`` / ``_road_end_here``."""
    env._road_end_here = False
    guide, road_map = getattr(env, "_guide", None), getattr(env, "road_map", None)
    if guide is not None and road_map is not None and frame.position:
        from .env import _xy
        px, py = _xy(frame.position)
        reach = road_map.road_ahead_m(guide[0], px, py, ROAD_END_LOOK_M)
        # The mapped road also "ends" at gaps between map areas, where the street
        # goes on; only stop when the forward LiDAR (0 deg, 40 m band) is blocked too.
        front_blocked = bool(frame.rays) and len(frame.rays) > 3 and frame.rays[3][-1] == 0.0
        env._road_end_ahead = reach < ROAD_END_LOOK_M and front_blocked
        if env._road_end_ahead:
            env._road_end_here = reach < ROAD_END_HERE_M
            return math.sqrt(2.0 * ROAD_END_DECEL_MPS2 * max(0.0, reach - ROAD_END_STOP_M))
    else:
        env._road_end_ahead = False
    return math.inf


def teacher_target_speed(env, frame) -> float:
    """The env's target speed, lowered for a red / amber light, a car or pedestrian ahead or a road end."""
    return min(env._target_speed(), light_target_speed(env, frame), car_ahead_target_speed(frame),
               pedestrian_target_speed(frame), road_end_speed(env, frame))


def choose_action(throttle: int, steer: int | None, road_aim: float, speed: float, target: float,
                  lateral_m: float = 0.0, aim_m: float = 0.0) -> int:
    """The action for a throttle label (speed_action) and a steering direction."""
    if not steer or throttle == 5:
        return throttle                         # straight; braking keeps the wheels straight
    right = steer > 0
    if aim_m > 0.0 and not teacher.needs_full_lock(lateral_m, aim_m, speed):
        # half lock is enough (2026-12-18). Half lock only exists with gentle throttle:
        # when the speed rule says coast, take it while not more than COAST_STEER_MARGIN
        # over the target, else coast straight (the correction waits a step).
        if throttle in (1, 2) or speed <= target + COAST_STEER_MARGIN_MPS:
            return 6 if right else 7
        return 0
    # full lock
    if throttle in (1, 2) and speed <= CORNER_CREEP_MPS:
        return 8 if right else 9                # slow, tight turn: creep on full lock
    # Also when coasting (2026-12-22): coasting had no speed limit here, and two full-lock steps
    # at 13-14 m/s swung the car ~25 deg on a straight road and put it on the kerb (10 of the
    # teacher's 15 off-road ends in the simulator).
    if speed <= FULL_LOCK_MAX_MPS:
        return 3 if right else 4                # coast on full lock round the corner
    return 6 if right else 7                    # too fast for full lock: half lock and slow down


def teacher_action(env, frame) -> tuple[int, int | None]:
    """(action, teacher steering) for the env's current frame."""
    steer = env._teacher_dir
    road_aim = getattr(env, "_teacher_road_aim_deg", 0.0)
    speed = frame.speed or 0.0
    target = teacher_target_speed(env, frame)
    throttle = speed_action(speed, target, road_aim)
    return choose_action(throttle, steer, road_aim, speed, target, getattr(env, "_teacher_lateral_m", 0.0),
                         getattr(env, "_teacher_aim_m", 0.0)), steer


def pedal_switches(pedals) -> int:
    """How often the drive went from gas to brake or back (coasting in between or not)."""
    sign = [s for s in np.sign(pedals) if s != 0]
    return int(sum(a != b for a, b in zip(sign, sign[1:])))


BAD_START_TRIES = 6          # start points drawn before a bad one is used anyway
START_LIGHT_MIN_M = 3.0      # a start closer to its light than this stands on the line

# Switch for a running training loop (2026-12-21): while this file exists, game drives that
# save data on --road-spawns train run with the script-owned traffic; tests (--no-save) never.
GAME_TRAFFIC_SWITCH = "models/game_traffic.on"
TRAFFIC_FLAG_FILE = "gtasa_traffic_on.txt"   # read by bridge/gtasa_perception.js (Fs.DoesFileExist)


TRAFFIC_DENSITIES = (6, 12, 18)              # cars; more than 6 needs its own flag file as well


def set_traffic(game_dir: Path, on: bool, cars: int = 6) -> None:
    """Switch the perception script's own traffic on or off. Every run sets it, and a
    traffic run switches it off again at exit, so it is never left on by accident."""
    import atexit
    for n in TRAFFIC_DENSITIES[1:]:
        level = Path(game_dir) / f"gtasa_traffic_{n}.txt"
        level.unlink(missing_ok=True)
        if on and n == cars:
            level.write_text(f"{n} cars (teacher_drive --traffic-cars)\n", encoding="utf-8")
            atexit.register(level.unlink, missing_ok=True)
    flag = Path(game_dir) / TRAFFIC_FLAG_FILE
    if on:
        flag.write_text("traffic on (teacher_drive --traffic)\n", encoding="utf-8")
        atexit.register(lambda: flag.unlink(missing_ok=True))
    else:
        flag.unlink(missing_ok=True)


class StartPoint(NamedTuple):
    """A fixed start (--start): a point on the road and a second one ahead of it."""
    x: float
    y: float
    z: float
    nx: float
    ny: float


def parse_start(text: str) -> StartPoint:
    """``x,y,z,nx,ny`` as a drive prints it after "[start]"."""
    return StartPoint(*(float(v) for v in text.split(",")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default="D:/games/GTA San Andreas/cleo_redux.log",
                        help="the game's cleo_redux.log (its folder also locates data/Paths)")
    parser.add_argument("--driver", choices=("teacher", "policy"), default="teacher")
    parser.add_argument("--model", default="models/gta_sa_ppo_v3_latest.zip")
    parser.add_argument("--decode", choices=("argmax", "steer"), default="argmax",
                        help="steer: pick left / straight / right by total probability first (policy_ensemble.py)")
    parser.add_argument("--brake-steer", action="store_true",
                        help="keep steering while the policy or a red light brakes (policy_ensemble.brake_steer)")
    parser.add_argument("--beta", type=float, default=0.0, help="share of steps the teacher drives (policy mode)")
    parser.add_argument("--seed", type=int, default=None, help="spawn choice seed (same junctions for every model)")
    parser.add_argument("--episodes", type=int, default=9)
    parser.add_argument("--scenarios", default=None,
                        help="comma-separated scenario ids to cycle (default: the training rotation); "
                             "'heldout' = the held-out evaluation routes")
    parser.add_argument("--deterministic", action="store_true", help="policy takes its most likely action")
    parser.add_argument("--red-hold", action="store_true",
                        help="with the policy: stop and hold at a red the camera has seen strongly for 2.5 s (drive_smoother.RedHold)")
    parser.add_argument("--light-guard", action="store_true",
                        help="camera-only red-light guard over the policy (src/gta_sa/light_guard.py)")
    parser.add_argument("--lidar-gap", action="store_true",
                        help="with --map-lights: slow and stop for what the forward lidar beam hits in our lane")
    parser.add_argument("--bend-speed", action="store_true",
                        help="with --map-lights: never faster than the map's speed for the bend ahead + 1 m/s")
    parser.add_argument("--map-lights", action="store_true",
                        help="map-localised mode: distance to the light from the lane map, colour from the camera "
                             "(src/gta_sa/map_light.py); replaces --light-guard, the red hold and FalseRed")
    parser.add_argument("--no-smooth", action="store_true",
                        help="send the policy's raw pedal steps (no src/gta_sa/drive_smoother.py)")
    parser.add_argument("--freeroam", action="store_true",
                        help="no route: spawn at a scenario start, then drive wherever the road goes; ends "
                             "only on crash / off-road / stuck / --max-steps. Reports distance driven")
    parser.add_argument("--max-steps", type=int, default=600, help="per episode")
    parser.add_argument("--road-spawns", choices=("train", "heldout"), default=None,
                        help="each episode starts at a random point on a road of --spawn-area (light_spawns."
                             "road_spawns) and drives on freely; 'heldout' = the 1-in-5 map cells kept for tests")
    parser.add_argument("--light-spawns", choices=("train", "heldout"), default=None,
                        help="each episode starts on the approach to a random traffic-light junction "
                             "of --spawn-area (src/gta_sa/light_spawns.py) and drives on freely; 'heldout' = "
                             "the junctions kept for testing")
    parser.add_argument("--start", nargs="+", type=parse_start, default=None, metavar="X,Y,Z,NX,NY",
                        help="drive from these fixed points in turn, as printed after [start] (demo)")
    parser.add_argument("--max-speed", type=float, default=math.inf,
                        help="policy with --map-lights: never faster than this (m/s); it weaves above ~10")
    parser.add_argument("--spawn-area", choices=("ls", "other", "all"), default="ls",
                        help="where --road-spawns / --light-spawns come from: ls = Los Santos (the held-out "
                             "tests), other = San Fierro, Las Venturas and the countryside, all = both")
    parser.add_argument("--out", default=None, help="DAgger .npz (default: data/dagger_<time>.npz)")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--bias", type=float, default=None, help="teacher: aim this far left of lane centre (m)")
    parser.add_argument("--band", type=float, default=None, help="teacher: straight-ahead band (m)")
    parser.add_argument("--lookahead", type=float, default=None, help="teacher: lookahead (s)")
    parser.add_argument("--save-frames", metavar="DIR", default=None,
                        help="save colour camera PNGs (+ labels.csv) while a light is within --frame-light-m")
    parser.add_argument("--save-road-frames", metavar="DIR", default=None,
                        help="save road camera JPEGs (+ labels.csv with the map's lane features) for the "
                             "lane detector")
    parser.add_argument("--road-frame-every", type=int, default=3, help="save every Nth step")
    parser.add_argument("--noise-prob", type=float, default=0.0,
                        help="per step, chance to start holding a random action for --noise-steps steps "
                             "(the car wanders off the lane centre; labels stay the teacher's)")
    parser.add_argument("--noise-steps", type=int, default=8)
    parser.add_argument("--frame-light-m", type=float, default=60.0)
    parser.add_argument("--frame-every", type=int, default=3, help="save every Nth step near a light")
    parser.add_argument("--frame-none-every", type=int, default=0,
                        help="also save every Nth step with NO light ahead (detector negatives); 0 = off")
    parser.add_argument("--frame-offpath-every", type=int, default=0,
                        help="also save every Nth step with lights NEAR (within NONE_CLEAR_M) but none on "
                             "our path, labelled 'offpath' (the detector learns they are not ours); 0 = off")
    parser.add_argument("--light-detector", default="models/light_detector.pt",
                        help="camera light detector feeding the light_* inputs ('' = none: the policy "
                             "sees no lights)")
    parser.add_argument("--junction-detector", default="",
                        help="road-camera distance-to-light model (src/gta_sa/junction_detector.py) replacing "
                             "the light detector's distance ('' = none)")
    parser.add_argument("--lane-detector", default="",
                        help="road-camera lane detector feeding the cam_* inputs ('' = none)")
    parser.add_argument("--camera-lanes-only", "--real-world", dest="camera_lanes_only", action="store_true",
                        help="the policy gets no road-map lane features (map_available = 0): it drives by "
                             "the lane camera; the teacher still uses the map for its labels")
    parser.add_argument("--paths-dir", default=None)
    parser.add_argument("--step-seconds", type=float, default=0.08)
    parser.add_argument("--traffic", action="store_true",
                        help="script-owned traffic: civilian cars with NPC drivers and pedestrians around the "
                             "car (bridge/gtasa_perception.js); off otherwise")
    parser.add_argument("--traffic-cars", type=int, choices=TRAFFIC_DENSITIES, default=6,
                        help="with --traffic in the game: this many cars around the car (default 6)")
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--sim", action="store_true",
                        help="drive in the simulator (src/gta_sa/sim_env.py) instead of the game: same inputs, "
                             "teacher, recording format; --traffic = simulated traffic")
    parser.add_argument("--sim-calibration", default="models/sim_calibration.npz",
                        help="recorded detector outputs for the simulator (tools/sim_calibrate.py)")
    parser.add_argument("--sim-lane-noise", type=float, default=1.0,
                        help="simulator: x the measured lane-camera error (outcome calibration)")
    parser.add_argument("--sim-binary-rays", action="store_true",
                        help="simulator: blocked / clear rays only (models trained before lidar distances)")
    parser.add_argument("--sim-no-randomize", action="store_true",
                        help="simulator: measured car / world values instead of random ones each episode")
    args = parser.parse_args()
    if args.map_lights and (args.camera_lanes_only or args.no_smooth):
        parser.error("--map-lights needs the road map (no --real-world) and the smoother (no --no-smooth)")
    if args.sim and (args.save_frames or args.save_road_frames):
        parser.error("the simulator renders no camera frames")
    if not args.enabled and not args.sim:
        parser.error("takes control of the game; pass --enabled")
    if args.bias is not None:
        teacher.TARGET_LEFT_BIAS_M = args.bias
    if args.band is not None:
        teacher.STEER_BAND_M = args.band
    if args.lookahead is not None:
        teacher.LOOKAHEAD_S = args.lookahead

    from .env import CameraStalled, GTASelfDriveEnv, _xy
    from .episode_log import EpisodeLog
    from .road_graph import NaviMap
    from .surfaces import load_surface_names

    if (not args.sim and not args.traffic and not args.no_save and args.road_spawns == "train"
            and Path(GAME_TRAFFIC_SWITCH).exists()):
        args.traffic = True
        print(f"[*] traffic on: {GAME_TRAFFIC_SWITCH} present (game practice drives on roads)")
    if not args.sim:
        set_traffic(Path(args.log).parent, args.traffic, args.traffic_cars)
    paths_dir = Path(args.paths_dir) if args.paths_dir else Path(args.log).parent / "data" / "Paths"
    road_map = NaviMap.load(paths_dir)
    surface_names = load_surface_names(paths_dir.parent) if (paths_dir.parent / "surfinfo.dat").is_file() else None
    if args.sim:
        from .sim_env import SimEnv
        from .road_graph import RoadGraph
        env = SimEnv(road_map, calibration=args.sim_calibration, seed=args.seed, graph=RoadGraph.load(paths_dir),
                     hide_map_lanes=args.camera_lanes_only, traffic=args.traffic,
                     randomize=not args.sim_no_randomize, ray_distances=not args.sim_binary_rays,
                     lane_noise=args.sim_lane_noise)
    else:
        env = GTASelfDriveEnv(args.log, enabled=True, step_seconds=args.step_seconds,
                              road_map=road_map, surface_names=surface_names,
                              light_detector=args.light_detector or None,
                              lane_detector=args.lane_detector or None, hide_map_lanes=args.camera_lanes_only,
                              junction_detector=args.junction_detector or None)
    env.abort_on_stale_camera = True      # a frozen game must not produce a recording
    model = None
    if args.driver == "policy":
        if "," in args.model or args.decode != "argmax" or args.brake_steer:
            model = PolicyEnsemble.load(args.model, args.decode)
            print(f"[*] {len(model.models)} model(s) driving together, decode {args.decode}")
        else:
            from sb3_contrib import RecurrentPPO
            model = RecurrentPPO.load(args.model, device="cpu")
    from .scenarios import HELDOUT_SCENARIO_IDS
    if args.scenarios == "heldout":
        scenario_ids = list(HELDOUT_SCENARIO_IDS)
    else:
        scenario_ids = [int(v) for v in args.scenarios.split(",")] if args.scenarios else None
    rng = np.random.default_rng(args.seed)
    # Own generator for the start points (2026-12-22): they were drawn from ``rng``, which the drive
    # also uses every step, so two runs with one seed got DIFFERENT starts after the first drive.
    spawn_rng = np.random.default_rng(None if args.seed is None else [args.seed, 1])
    spawns = None
    if args.light_spawns:
        from .light_spawns import is_heldout, light_spawns
        from .road_graph import RegionMap, RoadGraph
        region = RegionMap.load(paths_dir.parent)
        spawns = [s for s in light_spawns(road_map, RoadGraph.load(paths_dir), region, area=args.spawn_area)
                  if is_heldout(s) == (args.light_spawns == "heldout")]
        spawns = without_bad(spawns, load_bad_spawns())     # dirt tracks found earlier
        print(f"[*] {len(spawns)} {args.light_spawns} traffic-light approaches to spawn at ({args.spawn_area})")
    elif args.road_spawns:
        from .light_spawns import is_heldout, road_spawns
        from .road_graph import RegionMap, RoadGraph
        region = RegionMap.load(paths_dir.parent)
        spawns = [s for s in road_spawns(road_map, RoadGraph.load(paths_dir), region, area=args.spawn_area)
                  if is_heldout(s) == (args.road_spawns == "heldout")]
        spawns = without_bad(spawns, load_bad_spawns())     # dirt tracks found earlier
        print(f"[*] {len(spawns)} {args.road_spawns} road spawn points ({args.spawn_area})")
    if args.start:
        spawns = list(args.start)
    frame_dir = rgb = labels_csv = None
    if args.save_frames:
        from PIL import Image
        from .camera import RgbCameraReader
        frame_dir = Path(args.save_frames)
        frame_dir.mkdir(parents=True, exist_ok=True)
        rgb = RgbCameraReader()
        new = not (frame_dir / "labels.csv").exists()
        labels_csv = open(frame_dir / "labels.csv", "a", encoding="utf-8")
        if new:
            labels_csv.write("file,session,episode,step,light_group,phase,light_ahead_m,speed,"
                             "camera_unix_ms,perception_unix_ms,x,y,heading_deg,nearest_light_link_m\n")
        # Light links anywhere nearby (not just on the planned path): a frame only
        # counts as "no light" when none is within NONE_CLEAR_M, because lights of
        # junctions off the path are still visible (2026-11-24 first detector run).
        light_links = np.array([(l.x, l.y) for l in road_map.links if l.light_group in (1, 2)])
    road_dir = road_cam = road_csv = None
    if args.save_road_frames:
        from PIL import Image
        from .camera import RoadCameraReader
        from .lane_detector import LANE_TARGETS
        road_dir = Path(args.save_road_frames)
        road_dir.mkdir(parents=True, exist_ok=True)
        road_cam = RoadCameraReader()
        new = not (road_dir / "labels.csv").exists()
        road_csv = open(road_dir / "labels.csv", "a", encoding="utf-8")
        lane_idx = [KINEMATIC_FEATURE_NAMES.index(k) for k in LANE_TARGETS]
        if new:
            road_csv.write("file,session,episode,step,x,y,speed,camera_unix_ms,perception_unix_ms,"
                           + ",".join(LANE_TARGETS) + ",lane_err_m,dir_err_deg,turn_ahead_deg\n")
    session = time.strftime("%Y%m%d_%H%M%S") + f"_{args.driver}" + ("_sim" if args.sim else "")
    log = EpisodeLog(Path("models/sim_episodes.jsonl" if args.sim else "models/gta_sa_ppo_v3_episodes.jsonl"),
                     session=session)
    print(f"[*] {args.driver} driving, session {session}; teacher bias {teacher.TARGET_LEFT_BIAS_M} m, "
          f"band {teacher.STEER_BAND_M} m, lookahead {teacher.LOOKAHEAD_S} s")
    map_light, light_ms = (MapLightRule() if args.map_lights else None), None
    rows = {k: [] for k in ("obs", "labels", "throttle_label", "speed", "episode_id",
                            "lane_err_m", "dir_err_deg", "yaw_rate_dps", "turn_ahead_deg", "executed", "braked_by", "gap_m", "front_fan", "nearest",
                            # raw pose: lets later schema changes rebuild obs instead of re-driving
                            "position", "forward", "timestamp_ms", "scenario",
                            # light ahead (game state): group 0 = none, metres to its point, phase -1 = none
                            "light_group", "light_ahead_m", "light_phase",
                            # what the camera detector saw: P(none, red, amber, green), metres
                            "light_probs", "light_est_m",
                            # what the lane camera detector estimated (LANE_TARGETS, NaN = none)
                            "lane_pred",
                            # road camera frame saved for this step ('' = none), random-action steps
                            "road_frame", "noise",
                            # throttle / brake value sent to the car (the smoother's, or the action's own)
                            "pedal")}
    ray_dist_seen = False      # the game script sent lidar distances (ray_encoding)

    def save_rows():
        """Write the recording (atomically: a kill mid-write keeps the previous file)."""
        n = min(len(v) for v in rows.values())
        out = Path(args.out or f"data/dagger_{session}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".partial.npz")
        np.savez_compressed(
            tmp, **{k: np.asarray(v[:n]) for k, v in rows.items()},
            dataset_version=np.array(DATASET_VERSION),
            light_memory_version=np.array(LightMemory.VERSION),
            schema_fingerprint=np.array(compute_schema_fingerprint(use_camera=False)),
            feature_names=np.array(KINEMATIC_FEATURE_NAMES), labelled=np.array(True),
            # ray inputs: lidar hit fractions when the game script sends them (2026-12-18)
            ray_encoding=np.array("distance" if ray_dist_seen else "binary"),
        )
        os.replace(tmp, out)
        return n, out

    results = []
    light_totals = {"green": 0, "amber": 0, "RED": 0, "stops": 0}
    ep_start_row, stalled = 0, False
    try:
        for ep in range(args.episodes):
            ep_start_row = len(rows["obs"])
            spawn = None
            if spawns:
                if args.spawn_area == "all":
                    # half the drives in Los Santos (the tests), half on the rest of the map:
                    # uniform over all spawns would favour the other two cities (more spawns than LS)
                    in_ls = [x for x in spawns if region.is_los_santos(x.x, x.y)]
                    pool = in_ls if (spawn_rng.random() < 0.5 and in_ls) or len(in_ls) == len(spawns) else \
                        [x for x in spawns if not region.is_los_santos(x.x, x.y)]
                else:
                    pool = spawns
                for _ in range(1 if args.start else BAD_START_TRIES):
                    spawn = pool[ep % len(pool)] if args.start else pool[spawn_rng.integers(len(pool))]
                    obs, info = env.reset(options={"spawn": spawn})
                    # The road map does not know the surface: some starts stand on a beach, a dirt track
                    # or a pavement and ended as "offroad" before the car had moved. Draw another.
                    # Others stand on the stop line under the light (whatever it shows): the camera cannot
                    # see it, and leaving counted as a red run on step 1 (13 of 18 in a simulator test).
                    on_line = env._light is not None and env._light[1] < START_LIGHT_MIN_M
                    if args.sim:
                        ground = env._mapped_frame
                    else:                             # the wheels need a moment to touch down
                        time.sleep(0.4)
                        ground = env._read_frame()
                    bad_ground = not args.sim and env._surface_kind(ground) in ("offroad", "sidewalk")
                    if not on_line and not bad_ground:
                        break
                    print(f"[start skipped] ({spawn.x:.0f}, {spawn.y:.0f}): " + ("on a stop line" if on_line else
                          f"car stands on {env._surface_name(ground)}"), flush=True)
            else:
                obs, info = env.reset(options={"scenario": scenario_ids[ep % len(scenario_ids)]}
                                      if scenario_ids else None)
            if spawn is not None:
                print(f"[start] {spawn.x:.1f},{spawn.y:.1f},{spawn.z:.1f},{spawn.nx:.1f},{spawn.ny:.1f}", flush=True)
            state, start = None, np.ones(1, dtype=bool)
            road_end_still = 0      # teacher steps standing at a mapped road end (ROAD_END_STILL_STEPS)
            noise_left, noise_act, guard_count = 0, 0, 0
            smoother, false_red, false_red_steps = DriveSmoother(), FalseRed(), 0
            # --red-hold, or the guard on and models/red_hold.on present (switch for running sessions)
            hold_on = args.red_hold or (args.light_guard and Path("models/red_hold.on").exists())
            red_hold, hold_steps = (RedHold() if hold_on else None), 0
            fresh_light = True              # the light clock runs on from the last drive (signal_filter.py)
            lidar_gap = LidarGap()
            last_ms, pedals = None, []
            if args.freeroam or spawns:
                env.set_route_waypoints([])
            driven, last_xy, t0, errs = 0.0, None, time.monotonic(), []
            crossed = {GREEN: 0, AMBER: 0, RED: 0}       # lights passed, by phase at the line
            stops, prev_light, was_waiting = 0, None, False
            for step_i in range(args.max_steps):
                frame = env._mapped_frame          # road-map view of the frame obs came from
                t_action, t_steer = teacher_action(env, frame)
                act = t_action
                pedal, braked_by = None, 0          # 1 light rule, 2 gap to something ahead, 3 dead end
                if model is not None:
                    speed = float(frame.speed or 0.0)
                    seen = getattr(env, "_light_probs", None)
                    junction_m = float(seen[1]) if seen else float("nan")
                    red, green = float(obs[RED_MEMORY_I]), float(obs[GREEN_MEMORY_I])
                    now_ms = float(frame.timestamp_ms or 0.0)
                    dt = (now_ms - last_ms) / 1000.0 if last_ms else args.step_seconds
                    last_ms = now_ms
                    if map_light is not None and fresh_light:
                        map_light.new_drive((now_ms - light_ms) / 1000.0 if light_ms else math.inf)
                    fresh_light, light_ms = False, now_ms
                    p_obs = obs
                    map_cap, map_stop = math.inf, False
                    if map_light is not None:
                        map_cap, map_stop, colour = map_light.update(
                            seen[0] if seen else None, env._light, speed, dt)
                        if args.lidar_gap:
                            braked_by = int(map_stop)
                            gap, hard = lidar_gap.of(env, frame, speed, dt, at_red=map_stop)
                            braked_by = braked_by or 2 * int(hard)
                            map_cap, map_stop = min(map_cap, gap), map_stop or hard
                        map_cap = min(map_cap, args.max_speed)
                        if args.bend_speed:
                            map_cap = min(map_cap, env._target_speed() + 1.0)
                        # A dead end: the policy never learned to stop there (it drove on at 9 m/s and veered
                        # on to the pavement, show drive 2026-12-22).
                        end_cap = road_end_speed(env, frame)
                        map_cap, map_stop = min(map_cap, end_cap), map_stop or end_cap < ROAD_END_HOLD_MPS
                        braked_by = braked_by or 3 * int(map_stop)
                        # the policy sees the rule's verdict in its light inputs (none = no light of ours)
                        red, green = float(colour == "stop"), float(colour == "go")
                        p_obs = np.array(obs, copy=True)
                        p_obs[LIGHT_I:LIGHT_I + len(LIGHT_OBS_NONE)] = LIGHT_OBS_NONE if colour is None else (
                            red, 0.0, green, min(1.0, env._light[1] / LIGHT_DIST_NORM_M), red, green)
                    elif not args.no_smooth and false_red.update(red, green, junction_m, speed, dt):
                        false_red_steps += 1           # a "red" that never comes closer: not a light
                        red = green = 0.0
                        p_obs = np.array(obs, copy=True)
                        p_obs[LIGHT_I:LIGHT_I + len(LIGHT_OBS_NONE)] = LIGHT_OBS_NONE
                    p_action, state = model.predict(p_obs[None], state=state, episode_start=start, deterministic=args.deterministic)
                    start[:] = False
                    if rng.random() >= args.beta:
                        act = int(p_action[0])
                        if args.no_smooth:
                            if args.light_guard:
                                guarded = light_guard(act, red, green, junction_m, speed)
                                guard_count += guarded != act
                                act = guarded
                        else:
                            cap = map_cap if map_light is not None else (
                                red_speed_cap(red, green, junction_m) if args.light_guard else math.inf)
                            guard_count += speed > cap
                            near = (bool(frame.rays) and frame.rays[3][0] == RAY_BLOCKED) or min(
                                (o.front for o in (() if args.lidar_gap else   # lidar only: not the game's own car list
                                           (getattr(frame, "nearest_car", None), getattr(frame, "nearest_ped", None)))
                                 if o is not None and o.front > 0.0 and abs(o.left) < 3.0), default=99.0) < 20.0
                            pedal = smoother.pedal(ACTIONS[act][0], speed, dt, cap,
                                                   urgent=near or red >= RED_ON,
                                                   steering=abs(ACTIONS[act][1]) >= 0.5)
                        if map_light is not None and pedal is not None and pedal > 0.0 and act in (1, 2):
                            launch = map_light.launch_pedal(speed, map_cap, step_i)
                            pedal = pedal if launch is None else max(pedal, launch)
                        if map_stop:
                            act, pedal = 5, None
                            hold_steps += 1
                        elif map_light is None and red_hold is not None and red_hold.update(red, green, junction_m, speed, dt):
                            act, pedal = 5, None       # brake; at a standstill the env coasts
                            hold_steps += 1
                        if args.brake_steer and act == 5 and speed > 2.0:
                            side = brake_steer(model.last_probs)
                            if side:
                                pedal = ACTIONS[5][0] if pedal is None else pedal
                                act = 6 if side > 0 else 7
                noisy = False
                if noise_left > 0:
                    act, noise_left, noisy = noise_act, noise_left - 1, True
                elif args.noise_prob and step_i >= SKIP_AFTER_RESET_STEPS and rng.random() < args.noise_prob:
                    noise_act = int(rng.choice([0, 1, 3, 4, 6, 7, 8, 9]))
                    act, noise_left, noisy = noise_act, args.noise_steps - 1, True
                rows["noise"].append(noisy)
                if noisy:
                    pedal = None
                pedals.append(ACTIONS[act][0] if pedal is None else pedal)
                rows["pedal"].append(pedals[-1])
                road = frame.road
                target = env._lane_target_left
                ray_dist_seen = ray_dist_seen or bool(getattr(frame, "ray_dist", ()))
                rows["obs"].append(np.asarray(obs, dtype=np.float32))
                rows["labels"].append(t_action if t_steer is not None else -1)
                rows["throttle_label"].append(speed_action(frame.speed or 0.0, teacher_target_speed(env, frame),
                                                           getattr(env, "_teacher_road_aim_deg", 0.0)))
                rows["speed"].append(frame.speed or 0.0)
                rows["episode_id"].append(ep)
                ok = road is not None and target is not None
                rows["lane_err_m"].append(road.left - target if ok else np.nan)
                rows["dir_err_deg"].append(road.dir_err_deg if ok else np.nan)
                rows["yaw_rate_dps"].append(env._yaw_rate_dps)
                # Why the car stands (2026-12-22): which rule braked, what the front beams saw, the nearest car /
                # pedestrian of the game's list (front, left, speed). For reading a failed drive only.
                rows["braked_by"].append(braked_by)
                rows["gap_m"].append(lidar_gap.ahead_m)
                fan = (getattr(frame, "extra", None) or {}).get("front_fan") or ()
                rows["front_fan"].append([float(d) if isinstance(d, (int, float)) else np.nan for d in fan]
                                         if len(fan) == len(FAN_ANGLES_DEG) else [np.nan] * len(FAN_ANGLES_DEG))
                rows["nearest"].append([float(v if v is not None else np.nan) for o in
                                        (getattr(frame, "nearest_car", None), getattr(frame, "nearest_ped", None))
                                        for v in ((o.front, o.left, o.speed) if o is not None else (np.nan,) * 3)])
                rows["turn_ahead_deg"].append(env._turn_ahead_deg)
                rows["executed"].append(act)
                rows["position"].append(_xy(frame.position) if frame.position else (np.nan, np.nan))
                rows["forward"].append(tuple(frame.forward))
                rows["timestamp_ms"].append(float(frame.timestamp_ms or 0.0))
                rows["scenario"].append(int(env._current_scenario.id))
                lg = env._light
                ph = (frame.traffic_lights.ns if lg[0] == 1 else frame.traffic_lights.we)                     if lg is not None and frame.traffic_lights.available else None
                rows["light_group"].append(lg[0] if lg else 0)
                rows["light_ahead_m"].append(lg[1] if lg else np.nan)
                rows["light_phase"].append(-1 if ph is None else ph)
                seen = getattr(env, "_light_probs", None)
                rows["light_probs"].append(seen[0] if seen else np.full(4, np.nan, np.float32))
                rows["light_est_m"].append(seen[1] if seen else np.nan)
                lane_pred = getattr(env, "_lane_pred", None)
                rows["lane_pred"].append(lane_pred if lane_pred is not None else np.full(6, np.nan, np.float32))
                near = lg is not None and 0.0 < lg[1] <= args.frame_light_m
                px, py = _xy(frame.position) if frame.position else (np.nan, np.nan)
                nearest_link_m = float(np.min(np.hypot(light_links[:, 0] - px, light_links[:, 1] - py))) \
                    if rgb is not None and len(light_links) else float("nan")
                clear = lg is None and nearest_link_m > NONE_CLEAR_M
                offpath = lg is None and nearest_link_m <= NONE_CLEAR_M
                save = rgb is not None and step_i >= SKIP_AFTER_RESET_STEPS and (
                    (near and (step_i % args.frame_every == 0 or ph == 1))         # every amber frame
                    or (clear and args.frame_none_every and step_i % args.frame_none_every == 0)
                    or (offpath and args.frame_offpath_every and step_i % args.frame_offpath_every == 0))
                if save:
                    img, _, cam_ms = rgb.get_latest_frame()
                    pname = ({0: "green", 1: "amber", 2: "red"}.get(ph, "unknown") if near
                             else "offpath" if offpath else "none")
                    dist = lg[1] if near else float("nan")
                    # JPEG q95 without chroma subsampling: ~4x smaller than PNG, and
                    # 4:4:4 keeps tiny red/green light dots from being smeared.
                    name = f"{session}_ep{ep:03d}_s{step_i:04d}_{pname}_{dist:04.1f}m.jpg"
                    Image.fromarray(img).save(frame_dir / name, quality=95, subsampling=0)
                    labels_csv.write(f"{name},{session},{ep},{step_i},{lg[0] if lg else 0},{pname},{dist:.2f},"
                                     f"{frame.speed or 0.0:.2f},{cam_ms},{int(frame.timestamp_ms or 0)},"
                                     f"{px:.1f},{py:.1f},"
                                     f"{math.degrees(math.atan2(frame.forward[0], frame.forward[1])):.1f},"
                                     f"{nearest_link_m:.1f}\n")
                road_name = ""
                if (road_cam is not None and ok and step_i >= SKIP_AFTER_RESET_STEPS
                        and step_i % args.road_frame_every == 0):
                    try:
                        rimg, _, rcam_ms = road_cam.get_latest_frame()
                    except RuntimeError:
                        rimg = None
                    if rimg is not None and abs(time.time() * 1000.0 - rcam_ms) < 500:
                        name = road_name = f"{session}_ep{ep:03d}_s{step_i:04d}.jpg"
                        Image.fromarray(rimg).save(road_dir / name, quality=92)
                        # map values even in --real-world mode (obs has them zeroed)
                        o = np.asarray(getattr(env, "_full_obs", obs), dtype=np.float32)
                        rx, ry = _xy(frame.position) if frame.position else (np.nan, np.nan)
                        road_csv.write(f"{name},{session},{ep},{step_i},{rx:.1f},{ry:.1f},{frame.speed or 0.0:.2f},"
                                       f"{rcam_ms},{int(frame.timestamp_ms or 0)},"
                                       + ",".join(f"{o[j]:.4f}" for j in lane_idx)
                                       + f",{road.left - target:.3f},{road.dir_err_deg:.2f},"
                                         f"{env._turn_ahead_deg:.2f}\n")
                rows["road_frame"].append(road_name)
                if frame.position:
                    xy = _xy(frame.position)
                    if last_xy is not None and math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1]) < 15.0:
                        driven += math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1])
                    last_xy = xy
                if ok and (frame.speed or 0.0) > 3.0:
                    errs.append(abs(road.left - target))
                light, lights = env._light, frame.traffic_lights
                if prev_light is not None and prev_light[1] <= 10.0 and (
                        light is None or light[1] > prev_light[1] + 5.0):
                    if lights.available:            # the light we were about to reach is behind us
                        phase = lights.ns if prev_light[0] == 1 else lights.we
                        if phase in crossed:
                            crossed[phase] += 1
                prev_light = light
                waiting = env._waiting_at_light(frame) and (frame.speed or 0.0) < 0.5
                stops += waiting and not was_waiting
                was_waiting = waiting
                if args.freeroam and step_i and step_i % 250 == 0:
                    print(f"    ... {driven:5.0f} m in {time.monotonic() - t0:4.0f} s at "
                          f"({last_xy[0]:.0f}, {last_xy[1]:.0f}), {frame.speed or 0.0:4.1f} m/s, "
                          f"|lane err| median {np.median(errs[-250:]) if errs else float('nan'):.2f} m", flush=True)
                # Teacher at a dead end (2026-12-18): with no route it goes straight on at every
                # junction until a road ends (12 of 100 light runs), stops correctly and then
                # stood there ~150 steps until the "stuck" cut-off - a failure that was not one,
                # and a block of identical waiting labels. Stopped there: end the episode.
                if args.driver == "teacher" or map_light is not None:
                    standing = getattr(env, "_road_end_here", False) and (frame.speed or 0.0) < 0.5
                    road_end_still = road_end_still + 1 if standing else 0
                    if road_end_still >= ROAD_END_STILL_STEPS:
                        info = dict(info, termination_reason="road_end")
                        break
                obs, reward, terminated, truncated, info = env.step(act) if pedal is None else env.step(act, pedal=pedal)
                if terminated or truncated:
                    break
            end = info.get("episode_end") or {}
            if end:
                log.write(end, len(rows["obs"]))
            results.append((end.get("scenario_name", "?"), info.get("termination_reason") or "max_steps",
                            float(info.get("route_progress_m", 0.0))))
            if (spawn is not None and results[-1][1] == "offroad" and step_i < BAD_SPAWN_STEPS
                    and not region.is_los_santos(spawn.x, spawn.y)):
                # off-road right at a spawn outside Los Santos: a dirt track (light_spawns.BAD_SPAWNS_FILE)
                add_bad_spawn(spawn, (info.get("offroad_cause") or "")[:80].replace("\n", " "))
                spawns = without_bad(spawns, [(spawn.x, spawn.y)])
            if not args.no_save:
                save_rows()      # every episode: a killed run keeps the episodes it drove (2026-12-18)
            for name, phase in (("green", GREEN), ("amber", AMBER), ("RED", RED)):
                light_totals[name] += crossed[phase]
            light_totals["stops"] += stops
            light_note = (f"; lights passed: green {crossed[GREEN]}, amber {crossed[AMBER]}, RED {crossed[RED]}"
                          f", stopped at light {stops}x"
                          + (f", guard overrode {guard_count} steps" if args.light_guard else "")
                          + (f", false red ignored {false_red_steps} steps" if false_red_steps else "")
                          + (f", red hold {hold_steps} steps" if hold_steps else "")
                          + (f", gas/brake switches {pedal_switches(pedals)}" if model is not None else ""))
            if args.freeroam:
                reason = info.get("termination_reason") or "max_steps"
                detail = end.get("detail") or ""
                print(f"[ep {ep + 1}] freeroam from {results[-1][0] if end else env._current_scenario.name}: "
                      f"{driven:.0f} m in {time.monotonic() - t0:.0f} s, ended: {reason}"
                      f"{' (' + detail + ')' if detail else ''}"
                      f"{f' at ({last_xy[0]:.0f}, {last_xy[1]:.0f})' if last_xy else ''}, |lane err| median "
                      f"{np.median(errs) if errs else float('nan'):.2f} m, p90 "
                      f"{np.percentile(errs, 90) if errs else float('nan'):.2f} m{light_note}", flush=True)
            else:
                cause = info.get("offroad_cause") or ""
                print(f"[ep {ep + 1}] {results[-1][0]} {results[-1][1]} route {results[-1][2]:.0f} m"
                      f", lane offset {end.get('lane_offset_m')}{light_note}"
                      + (f" | offroad: {cause}" if cause else ""))
    except CameraStalled as error:
        # The episode in progress was driven on frozen images: drop it, keep the
        # earlier ones, and exit non-zero so tools/drive.sh waits for the game.
        stalled = True
        print(f"[!] {error}; dropping episode {ep + 1}", flush=True)
        for v in rows.values():
            del v[ep_start_row:]
    finally:
        env.close()
        log.close()
        if labels_csv is not None:
            labels_csv.close()
        if road_csv is not None:
            road_csv.close()
        # Saved even when the drive stops on an error (the game stopped answering,
        # 2026-11-24): the episodes before it are good data.
        if not args.no_save and rows["obs"]:
            n, out = save_rows()
            print(f"[+] Saved {n} teacher-labelled steps to {out}", flush=True)
    totals = light_totals
    if env.light_detector is not None:
        print(f"[=] light detector: {getattr(env, '_stale_light_frames', 0)} steps without a fresh camera frame")
    if getattr(env, 'lane_detector', None) is not None:
        print(f"[=] lane detector: {getattr(env, '_stale_lane_frames', 0)} steps without a fresh road frame")
    if any(totals.values()):
        print(f"[=] traffic lights: passed on green {totals['green']}, on amber {totals['amber']}, "
              f"ON RED {totals['RED']}; stopped and waited {totals['stops']}x")
    by_route: dict[str, list] = {}
    for name, reason, route in results:
        by_route.setdefault(name, []).append((reason, route))
    for name, items in sorted(by_route.items()):
        done = sum(r == "route_completed" for r, _ in items)
        print(f"[=] {name}: completed {done}/{len(items)}, median route "
              f"{float(np.median([m for _, m in items])):.0f} m")
    if stalled:
        raise SystemExit(3)      # camera stalled: tools/drive.sh waits for the game and retries


if __name__ == "__main__":
    main()

"""Recompute teacher labels for recorded DAgger data after a teacher change.

DAgger files from :mod:`src.gta_sa.teacher_drive` (dataset v2) store each step's
position, heading, speed and timestamp. Replaying those through the road map
(:class:`RoadObserver`, the same code the env runs) gives the teacher's inputs
again, so labels can follow an improved teacher without re-driving::

    python -m src.gta_sa.relabel data/dagger_*.npz --paths-dir "D:/games/GTA San Andreas/data/Paths"

``--check`` relabels with the CURRENT rule and only reports agreement with the
stored labels (nothing written) - a fidelity check of the replay.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

from .env import GTASelfDriveEnv, RoadObserver, target_speed
from .perception import PerceptionFrame, RoadFrame
from .road_graph import NaviMap
from .schema import (CAMERA_LANE_FEATURE_NAMES, KINEMATIC_DIMS, KINEMATIC_FEATURE_NAMES, LANE_OBS_NONE,
                     LIGHT_FEATURE_NAMES, LIGHT_OBS_NONE, LightMemory, MAP_DERIVED_FEATURE_NAMES, NAV_VERSION, nav_features,
                     compute_schema_fingerprint)
from .teacher_drive import speed_action, teacher_action

# The observer replays the env's road-map transform; give it the env's teacher too.
RoadObserver._teacher = GTASelfDriveEnv._teacher


def add_light_features(data: dict[str, np.ndarray]) -> bool:
    """Bring a recording's observations to the current schema. True if changed.

    Columns are matched by name (``feature_names``), so any older layout converts.
    Light features are rebuilt from the stored detector output (``light_probs``,
    ``light_est_m``) with the current LightMemory; recordings without the camera get
    "no light seen". Lane camera features keep their values, or "no estimate" when
    absent. The sat-nav features come from the recorded route turn (``turn_ahead_deg``).
    """
    obs = data["obs"]
    current = (str(data.get("schema_fingerprint")) == compute_schema_fingerprint(use_camera=False)
               and obs.shape[1] == KINEMATIC_DIMS)
    if (current and int(data.get("nav_version", 1)) == NAV_VERSION
            and ("light_probs" not in data or int(data.get("light_memory_version", 1)) == LightMemory.VERSION)):
        return False
    n = len(obs)
    names = [str(v) for v in data["feature_names"]] if "feature_names" in data else []
    if len(names) != obs.shape[1]:
        names = list(KINEMATIC_FEATURE_NAMES[:obs.shape[1]])      # legacy: a prefix of today's order
    defaults = dict(zip(LIGHT_FEATURE_NAMES, LIGHT_OBS_NONE))
    defaults.update(zip(CAMERA_LANE_FEATURE_NAMES, LANE_OBS_NONE))
    out = np.zeros((n, KINEMATIC_DIMS), dtype=np.float32)
    for j, name in enumerate(KINEMATIC_FEATURE_NAMES):
        if name in names:
            out[:, j] = obs[:, names.index(name)]
        elif name in defaults:
            out[:, j] = defaults[name]
    if "light_probs" in data:
        light = np.zeros((n, len(LIGHT_FEATURE_NAMES)), np.float32)
        memory, last_ep = LightMemory(), None
        for i in range(n):
            if data["episode_id"][i] != last_ep:
                memory, last_ep = LightMemory(), data["episode_id"][i]
            light[i] = memory.update(data["light_probs"][i], float(data["light_est_m"][i]),
                                     float(np.nan_to_num(data["speed"][i])))
        li = KINEMATIC_FEATURE_NAMES.index("light_red")
        out[:, li:li + len(LIGHT_FEATURE_NAMES)] = light
        data["light_memory_version"] = np.array(LightMemory.VERSION)
    turn = (np.nan_to_num(np.asarray(data["turn_ahead_deg"], np.float64)) if "turn_ahead_deg" in data
            else out[:, KINEMATIC_FEATURE_NAMES.index("turn_ahead")] * 90.0)
    ni = KINEMATIC_FEATURE_NAMES.index("nav_left")
    out[:, ni:ni + 2] = np.array([nav_features(float(t)) for t in turn], np.float32).reshape(n, 2)
    data["nav_version"] = np.array(NAV_VERSION)
    data["obs"] = out.astype(obs.dtype)
    data["schema_fingerprint"] = np.array(compute_schema_fingerprint(use_camera=False))
    data["feature_names"] = np.array(KINEMATIC_FEATURE_NAMES)
    return True


def fill_map_features(data: dict[str, np.ndarray], road_map: NaviMap) -> int:
    """Fill the road-map inputs of a camera-only recording from its stored poses (2026-12-22).

    For the map-localised mode (the car knows its pose on a lane map; lights and obstacles still
    come from camera and lidar). Replays the env's own transform and feature code, so the values are
    the ones the live env gives without --real-world. Returns the number of steps filled.
    """
    observer, last_ep, filled = RoadObserver(road_map), None, 0
    columns = [KINEMATIC_FEATURE_NAMES.index(k) for k in MAP_DERIVED_FEATURE_NAMES]
    obs = np.array(data["obs"], dtype=np.float32, copy=True)
    for i in range(len(obs)):
        if data["episode_id"][i] != last_ep:
            observer.reset()
            last_ep = data["episode_id"][i]
        x, y = data["position"][i]
        if not np.isfinite(x):
            continue
        # no road matched: the env then keeps the raw road frame; "no lane" (zeros) here
        full, frame = observer.observe(PerceptionFrame(
            sequence=i, tick=i, camera="replay", forward=tuple(float(v) for v in data["forward"][i]),
            position={"x": float(x), "y": float(y), "z": 0.0}, road=None,
            rays=((1.0, 1.0),) * 8,        # placeholder: keeps the feature columns in place
            speed=float(np.nan_to_num(data["speed"][i])), timestamp_ms=float(data["timestamp_ms"][i]) or None))
        obs[i, columns] = full[columns]
        filled += frame.road is not None
    obs[:, KINEMATIC_FEATURE_NAMES.index("map_available")] = 1.0
    data["obs"] = obs
    return filled


def mask_missed_lights(data: dict[str, np.ndarray], road_map: NaviMap) -> int:
    """Unlabel (-1) steps where the current light lookup finds a light the recording missed.

    The light's colour then is unknown (only the found light's phase is stored), so the
    recorded "drive on" label may be wrong. Returns how many labels were removed.
    """
    observer = RoadObserver(road_map)
    observer.road_map = road_map
    masked, last_ep = 0, None
    for i in range(len(data["obs"])):
        if data["episode_id"][i] != last_ep:
            observer.reset()
            last_ep = data["episode_id"][i]
        x, y = data["position"][i]
        if not np.isfinite(x):
            continue
        frame = PerceptionFrame(
            sequence=i, tick=i, camera="replay", forward=tuple(float(v) for v in data["forward"][i]),
            position={"x": float(x), "y": float(y), "z": 0.0},
            road=RoadFrame(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            speed=float(data["speed"][i]), timestamp_ms=float(data["timestamp_ms"][i]) or None,
        )
        observer._apply_road_map(frame)
        if observer._light is not None and int(data["light_group"][i]) == 0 and data["labels"][i] >= 0:
            data["labels"][i] = -1
            masked += 1
    return masked


def relabel(data: dict[str, np.ndarray], road_map: NaviMap) -> tuple[np.ndarray, np.ndarray]:
    """(labels, throttle_label) under the current teacher; -1 where it has no lane."""
    observer = RoadObserver(road_map)
    observer.road_map = road_map
    observer._target_speed = lambda: target_speed(observer._turn_ahead_deg)
    labels = np.full(len(data["obs"]), -1, dtype=np.int64)
    throttle = np.asarray(data["throttle_label"], dtype=np.int64).copy()
    last_ep = None
    for i in range(len(labels)):
        if data["episode_id"][i] != last_ep:
            observer.reset()
            last_ep = data["episode_id"][i]
        x, y = data["position"][i]
        if not np.isfinite(x):
            continue
        frame = PerceptionFrame(
            sequence=i, tick=i, camera="replay", forward=tuple(float(v) for v in data["forward"][i]),
            position={"x": float(x), "y": float(y), "z": 0.0},
            road=RoadFrame(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            speed=float(data["speed"][i]), timestamp_ms=float(data["timestamp_ms"][i]) or None,
        )
        frame = observer._apply_road_map(frame)
        if observer._lane is None:
            continue
        observer._teacher_dir = observer._teacher(frame)
        if observer._teacher_dir is None:
            continue
        labels[i], _ = teacher_action(observer, frame)
        throttle[i] = speed_action(frame.speed or 0.0, observer._target_speed(),
                                   getattr(observer, "_teacher_road_aim_deg", 0.0))
    return labels, throttle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--paths-dir", required=True)
    parser.add_argument("--check", action="store_true", help="report agreement only, write nothing")
    parser.add_argument("--mask-missed-lights", action="store_true",
                        help="recordings made with the light-aware teacher: only unlabel steps at lights "
                             "the recording's lookup missed (relabelling would drop every light stop)")
    args = parser.parse_args()
    road_map = NaviMap.load(args.paths_dir)
    for path in sorted({p for pattern in args.files for p in glob.glob(pattern)}):
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        if not args.check and add_light_features(data):
            print(f"[migrate] {path}: rebuilt light features ({'from the detector' if 'light_probs' in data else 'none seen'})")
            np.savez_compressed(path, **data)
        if "position" not in data or "labelled" not in data:
            print(f"[skip] {path}: no recorded pose")
            continue
        if args.mask_missed_lights:
            if "light_probs" in data:
                n = mask_missed_lights(data, road_map)
                print(f"[mask] {path}: unlabelled {n} steps at lights the recording missed")
                if not args.check:
                    np.savez_compressed(path, **data)
            continue
        if "light_probs" in data:
            # Replayed frames carry no light state: relabelling would erase every light stop.
            print(f"[skip] {path}: recorded with the light-aware teacher (use --mask-missed-lights)")
            continue
        labels, throttle = relabel(data, road_map)
        old = data["labels"]
        both = (old >= 0) & (labels >= 0)
        changed = int(np.sum(both & (old != labels)))
        print(f"[{'check' if args.check else 'relabel'}] {path}: {len(old)} steps, "
              f"agreement {np.mean(old[both] == labels[both]):.1%} on {both.sum()} labelled, {changed} changed")
        if not args.check:
            data["labels"], data["throttle_label"] = labels, throttle
            np.savez_compressed(path, **data)


if __name__ == "__main__":
    main()

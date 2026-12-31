"""Record GTA's own AI driver as expert demonstrations for behaviour cloning.

The control script's autopilot hands the car to a game AI driver
(``Task.CarDriveWander``), which wanders the road network, keeps its lane and
stops for lights. Every perception frame then carries the AI's applied controls
(steer / gas / brake / handbrake from the vehicle struct, see
reports/ghidra_perception_findings.md section 1). This module turns those frames
into training data with exactly the observation the RL policy sees
(:class:`RoadObserver`, kinematic only), plus the raw lane-keeping values the
steering teacher (:mod:`src.gta_sa.teacher`) labels from.

Live recording (takes control of the running game; ``--enabled`` required)::

    python -m src.gta_sa.record_autopilot --log "D:/games/GTA San Andreas/cleo_redux.log" \\
        --minutes 20 --enabled

A recording made with an older observation schema is rebuilt from its stored
positions, headings and sensor columns (no game needed)::

    python -m src.gta_sa.record_autopilot --migrate data/autopilot_old.npz \
        --paths-dir "D:/games/GTA San Andreas/data/Paths"

Offline, from an existing log of autopilot driving::

    python -m src.gta_sa.record_autopilot --log <log> --from-log --out data/autopilot_demos.npz
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from .env import RoadObserver
from .perception import (
    CarHealth, DetectedEntity, PerceptionFrame, PerceptionTailReader, RoadFrame, read_perceptions,
)
from .road_graph import NaviMap
from .schema import (
    KINEMATIC_FEATURE_NAMES, RAY_ANGLES_DEG, RAY_RANGES, compute_schema_fingerprint,
)

# A position jump or time gap this large means a teleport/reset: new episode.
EPISODE_JUMP_M = 15.0
EPISODE_GAP_MS = 2000.0
# 2: adds the teacher inputs (lane_err_m, dir_err_deg, yaw_rate_dps, turn_ahead_deg).
DATASET_VERSION = 2
TEACHER_KEYS = ("lane_err_m", "dir_err_deg", "yaw_rate_dps", "turn_ahead_deg")


def _xy(frame: PerceptionFrame) -> tuple[float, float]:
    pos = frame.position
    return (float(pos["x"]), float(pos["y"])) if isinstance(pos, dict) else (float(pos.x), float(pos.y))


def build_dataset(frames: list[PerceptionFrame], road_map: NaviMap) -> dict[str, np.ndarray]:
    """Observation and raw expert controls for every usable frame."""
    observer = RoadObserver(road_map)
    rows = {k: [] for k in ("obs", "steer", "gas", "brake", "handbrake", "speed",
                            "forward", "position", "timestamp_ms", "episode_id") + TEACHER_KEYS}
    episode, last = 0, None
    for frame in frames:
        if frame.controls is None or not frame.position:
            continue
        if last is not None:
            jump = math.hypot(*(a - b for a, b in zip(_xy(frame), _xy(last))))
            gap = (frame.timestamp_ms or 0.0) - (last.timestamp_ms or 0.0)
            if jump > EPISODE_JUMP_M or gap > EPISODE_GAP_MS or gap < 0:
                episode += 1
                observer.reset()
        last = frame
        obs, seen = observer.observe(frame)
        _teacher_inputs(rows, observer, seen)
        c = frame.controls
        rows["obs"].append(obs)
        rows["steer"].append(c.steer)
        rows["gas"].append(c.gas)
        rows["brake"].append(c.brake)
        rows["handbrake"].append(c.handbrake)
        rows["speed"].append(frame.speed if frame.speed is not None else np.nan)
        rows["forward"].append(frame.forward)
        rows["position"].append(_xy(frame))
        rows["timestamp_ms"].append(frame.timestamp_ms or 0.0)
        rows["episode_id"].append(episode)
    if not rows["obs"]:
        raise ValueError("no frames with vehicle controls and position; is the perception script current?")
    return {
        "obs": np.asarray(rows["obs"], dtype=np.float32),
        "steer": np.asarray(rows["steer"], dtype=np.float32),
        "gas": np.asarray(rows["gas"], dtype=np.float32),
        "brake": np.asarray(rows["brake"], dtype=np.float32),
        "handbrake": np.asarray(rows["handbrake"], dtype=bool),
        "speed": np.asarray(rows["speed"], dtype=np.float32),
        "forward": np.asarray(rows["forward"], dtype=np.float32),
        "position": np.asarray(rows["position"], dtype=np.float32),
        "timestamp_ms": np.asarray(rows["timestamp_ms"], dtype=np.float64),
        "episode_id": np.asarray(rows["episode_id"], dtype=np.int32),
        **{k: np.asarray(rows[k], dtype=np.float32) for k in TEACHER_KEYS},
    }


def _teacher_inputs(rows: dict, observer: RoadObserver, frame: PerceptionFrame) -> None:
    """Lane error / heading error / turning in metres and degrees.

    NaN without a road-map lane of the car's own direction: off the map, or on a
    link the map reads as one-way the other way (20% of the 2026-11-22
    recording, mostly dual carriageways). The lane error would be meaningless there.
    """
    road = frame.road
    target = observer._lane_target_left
    if road is None or target is None:
        lane_err = dir_err = np.nan
    else:
        lane_err = road.left - target
        dir_err = road.dir_err_deg
    rows["lane_err_m"].append(lane_err)
    rows["dir_err_deg"].append(dir_err)
    rows["yaw_rate_dps"].append(observer._yaw_rate_dps)
    rows["turn_ahead_deg"].append(observer._turn_ahead_deg)


def _replay_frame(old_obs: np.ndarray, position, forward, speed: float, timestamp_ms: float) -> PerceptionFrame:
    """A perception frame carrying what an old-schema row recorded.

    The road map recomputes every road feature from position and heading; the
    sensor columns (rays, nearest car / ped, damage) are layout-stable since v1.
    Without a road-map match the recorded road offset (+-10 m) and heading error
    (v2 scale: / 180 deg) are kept.
    """
    def entity(value):
        return DetectedEntity(float(value) * 60.0, 0.0, 0.0) if value < 1.0 else None
    rays = tuple(tuple(float(v) for v in old_obs[7 + 2 * i: 9 + 2 * i]) for i in range(len(RAY_ANGLES_DEG)))
    return PerceptionFrame(
        sequence=0, tick=0, camera="replay", forward=(float(forward[0]), float(forward[1])),
        position={"x": float(position[0]), "y": float(position[1]), "z": 0.0},
        ray_angles_deg=RAY_ANGLES_DEG, ray_ranges=RAY_RANGES, rays=rays,
        nearest_car=entity(old_obs[4]), nearest_ped=entity(old_obs[5]),
        road=RoadFrame(0.0, 0.0, 0.0, 0.0, float(old_obs[2]) * 10.0, float(old_obs[3]) * 180.0),
        car_health=CarHealth(1000, bool(old_obs[6] > 0.5)),
        timestamp_ms=float(timestamp_ms) or None,
        speed=None if not np.isfinite(speed) else float(speed),
    )


def migrate_dataset(data: dict[str, np.ndarray], road_map: NaviMap) -> dict[str, np.ndarray]:
    """Rebuild a v2-schema recording's observations (and teacher inputs) in the current schema."""
    if int(data.get("dataset_version", 1)) >= DATASET_VERSION and \
            str(data["schema_fingerprint"]) == compute_schema_fingerprint(use_camera=False):
        raise ValueError("recording already uses the current schema")
    observer = RoadObserver(road_map)
    out = {k: v for k, v in data.items()
           if k not in ("obs", "dataset_version", "schema_fingerprint", "feature_names")}
    rows = {k: [] for k in ("obs",) + TEACHER_KEYS}
    last_episode = None
    for i in range(len(data["obs"])):
        if data["episode_id"][i] != last_episode:
            observer.reset()
            last_episode = data["episode_id"][i]
        frame = _replay_frame(data["obs"][i], data["position"][i], data["forward"][i],
                              data["speed"][i], data["timestamp_ms"][i])
        obs, seen = observer.observe(frame)
        rows["obs"].append(obs)
        _teacher_inputs(rows, observer, seen)
    out["obs"] = np.asarray(rows["obs"], dtype=np.float32)
    for k in TEACHER_KEYS:
        out[k] = np.asarray(rows[k], dtype=np.float32)
    return out


def save_dataset(data: dict[str, np.ndarray], out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, **data,
        dataset_version=np.array(DATASET_VERSION),
        schema_fingerprint=np.array(compute_schema_fingerprint(use_camera=False)),
        feature_names=np.array(KINEMATIC_FEATURE_NAMES),
    )
    return out


def summarize(data: dict[str, np.ndarray]) -> str:
    pos, ep = data["position"], data["episode_id"]
    same = ep[1:] == ep[:-1]
    metres = float(np.sum(np.hypot(*(pos[1:] - pos[:-1]).T)[same]))
    speed = data["speed"][np.isfinite(data["speed"])]
    return (f"{len(ep)} frames, {int(ep.max()) + 1} episodes, {metres / 1000:.2f} km driven, "
            f"speed median {np.median(speed) if len(speed) else float('nan'):.1f} m/s, "
            f"steering non-zero in {np.mean(np.abs(data['steer']) > 0.02):.0%} of frames")


def record_live(log: str, minutes: float, address: int | None) -> list[PerceptionFrame]:
    from .control import AUTOPILOT_DISABLE, AUTOPILOT_ENABLE, MemoryActionTransport, find_control_event

    if address is None:
        address = find_control_event(log).address
    transport = MemoryActionTransport.attach(address, enabled=True)
    reader = PerceptionTailReader(log)
    reader.seek_to_end()
    frames: list[PerceptionFrame] = []
    deadline = time.monotonic() + minutes * 60.0
    next_report = time.monotonic() + 30.0
    transport.set_autopilot(AUTOPILOT_ENABLE)
    print(f"[*] Autopilot on; recording for {minutes:g} min (Ctrl+C stops early and keeps the data)")
    try:
        while time.monotonic() < deadline:
            frames.extend(reader.poll())
            if time.monotonic() >= next_report:
                with_ctl = sum(1 for f in frames if f.controls is not None)
                print(f"[*] {len(frames)} frames ({with_ctl} with controls)")
                next_report += 30.0
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("[!] Stopped early; saving what was recorded")
    finally:
        try:
            transport.set_autopilot(AUTOPILOT_DISABLE)
        finally:
            transport.stop()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", help="cleo_redux.log of the running (or recorded) game")
    parser.add_argument("--migrate", metavar="NPZ", help="rebuild an older recording in the current schema")
    parser.add_argument("--out", default=None, help="output .npz (default: data/autopilot_<time>.npz)")
    parser.add_argument("--minutes", type=float, default=20.0, help="live recording length")
    parser.add_argument("--paths-dir", default=None, help="game data/Paths (default: <log folder>/data/Paths)")
    parser.add_argument("--address", type=lambda v: int(v, 0), help="control scratch address (default: from log)")
    parser.add_argument("--from-log", action="store_true", help="build from frames already in --log, no game control")
    parser.add_argument("--enabled", action="store_true", help="explicitly allow taking control of the game")
    args = parser.parse_args()

    if not args.log and not (args.migrate and args.paths_dir):
        parser.error("--log is required (or --migrate with --paths-dir)")
    paths_dir = Path(args.paths_dir) if args.paths_dir else Path(args.log).parent / "data" / "Paths"
    road_map = NaviMap.load(paths_dir)
    if args.migrate:
        with np.load(args.migrate) as f:
            old = {k: f[k] for k in f.files}
        data = migrate_dataset(old, road_map)
        out = args.out or str(Path(args.migrate).with_name(Path(args.migrate).stem + "_v3.npz"))
        print(f"[+] {summarize(data)}")
        print(f"[+] Saved {save_dataset(data, out)}")
        return
    if args.from_log:
        frames = read_perceptions(args.log)
    else:
        if not args.enabled:
            parser.error("live recording turns on the game autopilot; pass --enabled (or use --from-log)")
        frames = record_live(args.log, args.minutes, args.address)
    data = build_dataset(frames, road_map)
    out = args.out or f"data/autopilot_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    print(f"[+] {summarize(data)}")
    print(f"[+] Saved {save_dataset(data, out)}")


if __name__ == "__main__":
    main()

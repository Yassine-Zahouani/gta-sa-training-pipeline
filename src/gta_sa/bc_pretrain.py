"""Behaviour cloning of GTA's AI driver into the RecurrentPPO policy used by train_rl.

Input: datasets from :mod:`src.gta_sa.record_autopilot`. Each frame's throttle
and brake come from GTA's AI driver; its steering comes from the lane-keeping
teacher (:mod:`src.gta_sa.teacher`) wherever the car is on a mapped lane of its
own direction, because the AI's own steering follows its path splines and is
not predictable from the observation. Training windows are randomly shifted
sideways / rotated (and relabelled by the teacher) so the policy also sees how
to recover from positions the AI never drove. The labels map to the 8 discrete
actions; the policy (same network
as a fresh ``train_rl`` model) is trained on whole driving sequences so the LSTM
learns timing too. The result is saved as ``<output>_latest.zip`` plus its schema
file, which ``train_rl`` resumes from automatically.

    python -m src.gta_sa.bc_pretrain --data data/autopilot_*.npz

Only the policy (actor) is trained; the value head starts untrained, so begin the
following RL run at a modest learning rate.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from .env import hide_map_lane_features, road_edge_features
from .record_autopilot import TEACHER_KEYS
from .schema import (
    MAP_DERIVED_FEATURE_NAMES,
    ACTIONS, DIR_ERR_NORM_DEG, KINEMATIC_DIMS, KINEMATIC_FEATURE_NAMES, LANE_ERR_NORM_M, RAY_FEATURE_NAMES,
    compute_schema_fingerprint, compute_sensor_schema,
)
from .teacher import LEFT, RIGHT, lane_keep_steer

# Below this steering angle (radians) the expert is driving straight.
STEER_DEADBAND_RAD = 0.08
# Expert gas above these = "standard cruise" (0.65) / "gentle forward" (0.35).
# GTA's AI holds its cruise speed with very light throttle (~0.015 gas keeps
# 9.9 m/s), while gas exactly 0 when moving means real coasting (-1.5 m/s^2,
# junction approaches). So any throttle at all counts as driving forward.
GAS_CRUISE = 0.15
GAS_GENTLE = 0.005
BRAKE_ON = 0.3
# Long recordings are cut into segments of this many frames so whole segments
# can be held out for validation (~1 min at the recorder's frame rate).
SEGMENT_FRAMES = 1800
# Share of training windows shifted sideways (uniform +-AUG_SHIFT_M) and rotated
# (+-AUG_HEADING_DEG), with teacher steering labels recomputed for the new pose.
AUG_FRACTION = 0.5
AUG_SHIFT_M = 1.5
AUG_HEADING_DEG = 6.0
# Throttle part of a label, before steering is added.
_BRAKE = 5
_LANE_ERR = KINEMATIC_FEATURE_NAMES.index("lane_err")
_ROAD_LEFT = KINEMATIC_FEATURE_NAMES.index("road_left")
_DIR_ERR = KINEMATIC_FEATURE_NAMES.index("road_dir_err")
_EDGES = KINEMATIC_FEATURE_NAMES.index("prox_right")


def steer_right_sign(data: dict[str, np.ndarray], min_speed: float = 3.0) -> float:
    """+1 or -1 so that ``sign * steer`` is positive when the car turns right.

    Calibrated from the data (steer angle vs. the car's actual yaw rate) instead
    of assumed: the action set's +0.5 steer is the RIGHT key.
    """
    fwd, ep, steer, speed = data["forward"], data["episode_id"], data["steer"], data["speed"]
    same = (ep[1:] == ep[:-1]) & (np.nan_to_num(speed[1:]) > min_speed)
    a, b = fwd[:-1][same], fwd[1:][same]
    yaw_ccw = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))
    s = steer[1:][same]
    if len(s) < 50 or np.std(s) < 1e-3 or np.std(yaw_ccw) < 1e-6:
        raise ValueError("not enough moving, steering frames to calibrate the steering sign")
    corr = float(np.corrcoef(s, yaw_ccw)[0, 1])
    if abs(corr) < 0.2:
        raise ValueError(f"steering does not track the car's turning (corr {corr:.2f}); check the recording")
    return -1.0 if corr > 0 else 1.0     # steer correlated with CCW (left) yaw -> right is negative


def throttle_labels(data: dict[str, np.ndarray]) -> np.ndarray:
    """Straight-ahead action for each frame's expert pedals: coast 0 / gentle 1 / cruise 2 / brake 5."""
    gas, brake = data["gas"], data["brake"]
    out = np.where(gas > GAS_CRUISE, 2, np.where(gas > GAS_GENTLE, 1, 0))
    return np.where((brake > BRAKE_ON) | (gas < -GAS_GENTLE), _BRAKE, out).astype(np.int64)


def combine(throttle: np.ndarray, steer: np.ndarray) -> np.ndarray:
    """Discrete action for a throttle label and a steering direction (+1 right, -1 left)."""
    moving = (throttle == 1) | (throttle == 2)
    out = throttle.copy()
    out[(steer == RIGHT) & moving] = 6
    out[(steer == LEFT) & moving] = 7
    out[(steer == RIGHT) & (throttle == 0)] = 3
    out[(steer == LEFT) & (throttle == 0)] = 4
    return out                                   # braking keeps the wheels straight


def teacher_steer(lane_err, dir_err, speed, yaw_rate, turn_ahead) -> np.ndarray:
    """Teacher direction per frame; 2 where it has no valid lane to judge."""
    out = np.full(len(lane_err), 2, dtype=np.int64)
    for i in range(len(lane_err)):
        d = lane_keep_steer(float(lane_err[i]), float(dir_err[i]), float(np.nan_to_num(speed[i])),
                            float(yaw_rate[i]), float(turn_ahead[i]))
        if d is not None:
            out[i] = d
    return out


def expert_steer(data: dict[str, np.ndarray], right_sign: float) -> np.ndarray:
    steer_right = right_sign * data["steer"]
    return np.where(steer_right > STEER_DEADBAND_RAD, RIGHT,
                    np.where(steer_right < -STEER_DEADBAND_RAD, LEFT, 0)).astype(np.int64)


def label_actions(data: dict[str, np.ndarray], right_sign: float) -> np.ndarray:
    """One of the 8 discrete actions per frame: expert pedals, teacher steering where valid."""
    steer = expert_steer(data, right_sign)
    if all(k in data for k in TEACHER_KEYS):
        teach = teacher_steer(data["lane_err_m"], data["dir_err_deg"], data["speed"],
                              data["yaw_rate_dps"], data["turn_ahead_deg"])
        steer = np.where(teach != 2, teach, steer)
    return combine(throttle_labels(data), steer)


# Steps where the camera light decides the action: approaching a red /
# amber light (game state, within LIGHT_WEIGHT_M). They are a few percent of all
# steps, and with equal
# weight the policy saw red (P 0.9+) yet braked on 3-25% of approach steps where
# the teacher braked on 40-85% (DAgger round lt3, 2026-11-24).
# (Weighting "red seen, no light on our path -> go" steps as well pushed the policy
# to drive off while waiting at a red: lt4.)
LIGHT_WEIGHT_M = 40.0


def light_step_weights(data: dict[str, np.ndarray], weight: float) -> np.ndarray:
    """Per-step loss weight: ``weight`` for light-decision steps (see above), else 1."""
    w = np.ones(len(data["obs"]), dtype=np.float32)
    if weight == 1.0 or "light_phase" not in data:
        return w
    ahead = np.nan_to_num(np.asarray(data["light_ahead_m"], dtype=np.float64), nan=np.inf)
    # Moving only: standing at a red is plentiful and the policy already holds it.
    moving = np.nan_to_num(np.asarray(data["speed"], dtype=np.float64)) > 0.5
    stop_light = np.isin(data["light_phase"], (1, 2)) & (ahead <= LIGHT_WEIGHT_M) & moving
    w[stop_light] = weight
    return w


# Steps where the teacher sees no light of ours but the camera's red memory is above
# this: the teacher drives on (lights its map lacks, cross streets), which would
# teach "red seen = go". With --mask-unseen-red their accelerating labels are dropped.
UNSEEN_RED_MEMORY = 0.5
GO_ACTIONS = (1, 2, 6, 7, 8, 9)


def mask_unseen_red(data: dict[str, np.ndarray], labels: np.ndarray) -> int:
    """Unlabel (-1) accelerating teacher labels while a red is remembered but no light is known."""
    if "light_phase" not in data:
        return 0
    red_memory = data["obs"][:, KINEMATIC_FEATURE_NAMES.index("red_memory")]
    m = (data["light_phase"] == -1) & (red_memory > UNSEEN_RED_MEMORY) & np.isin(labels, GO_ACTIONS)
    labels[m] = -1
    return int(m.sum())


# Steps where the policy, driving, did something else than the teacher says: steered
# to the other side, or pressed on where the teacher brakes / holds. The visual drive
# review (2026-12-09) showed the curb hits and red-light creeps come out of short runs
# of these (steered against the teacher on 53-74% of the last 25 steps before leaving
# the road; accelerated on ~40% of the teacher's brake / coast steps), drowned among
# thousands of easy straight-road steps. --mistake-weight gives them more loss weight.
def mistake_steps(data: dict[str, np.ndarray], labels: np.ndarray) -> np.ndarray:
    """Bool per step: the executed action disagreed with the teacher label (policy steps only)."""
    if "executed" not in data:
        return np.zeros(len(labels), dtype=bool)
    ex = np.asarray(data["executed"], dtype=np.int64)
    ok = labels >= 0
    if "noise" in data:
        ok &= ~np.asarray(data["noise"], dtype=bool)      # random actions are not the policy's
    side = np.sign([a[1] for a in ACTIONS])
    go = np.array([a[0] > 0 for a in ACTIONS])
    brake = np.array([a[0] < 0 for a in ACTIONS])
    lab = np.clip(labels, 0, len(ACTIONS) - 1)
    exc = np.clip(ex, 0, len(ACTIONS) - 1)
    # clear errors only: steering the opposite way, or gas where the teacher brakes
    # (any difference at all marked 44% of all steps: mostly straight vs a slight nudge)
    return ok & ((side[exc] * side[lab] < 0) | (go[exc] & brake[lab]))


def hold_unseen_green(data: dict[str, np.ndarray], labels: np.ndarray) -> int:
    """Hold (no throttle) where the teacher sets off at a green the camera has not seen yet:
    the light is green on the map, but the camera still remembers red and no green.

    The teacher reads the light from the game, often before the camera sees it change;
    those go-labels teach "go although the camera says red" (v11: 36% of slow go-labels
    at greens, and the policy crept through reds after stopping). Once the red memory
    fades (LIGHT_MEMORY_HALF_LIFE_S) or the green is seen, the teacher's go stands.
    """
    if "light_phase" not in data:
        return 0
    obs = data["obs"]
    red_memory = obs[:, KINEMATIC_FEATURE_NAMES.index("red_memory")]
    green_memory = obs[:, KINEMATIC_FEATURE_NAMES.index("green_memory")]
    m = ((data["light_phase"] == 0) & (red_memory > UNSEEN_RED_MEMORY) & (green_memory < 0.5)
         & np.isin(labels, list(NO_GAS)))
    labels[m] = [NO_GAS[int(a)] for a in labels[m]]
    return int(m.sum())


# Same steering without throttle, for the hold rule below.
NO_GAS = {1: 0, 2: 0, 6: 3, 7: 4, 8: 3, 9: 4}


def hold_at_red(data: dict[str, np.ndarray], labels: np.ndarray) -> int:
    """Re-derive the throttle of labels at a red / amber with teacher_drive's current
    light rule (light_cap), keeping each label's steering side. Recordings carry the
    light's phase, distance and the speed, so labels from older rules (e.g. the far
    stop before v13) teach the current one. Returns how many labels changed."""
    from .env import target_speed
    from .teacher_drive import LIGHT_STOP_BEFORE_M, light_cap, speed_action
    if "light_phase" not in data:
        return 0
    phase = np.asarray(data["light_phase"])
    ahead = np.nan_to_num(np.asarray(data["light_ahead_m"], np.float64), nan=np.inf)
    speed = np.nan_to_num(np.asarray(data["speed"], np.float64))
    turn = np.nan_to_num(np.asarray(data.get("turn_ahead_deg", np.zeros(len(phase))), np.float64))
    idx = np.flatnonzero(np.isin(phase, (1, 2)) & np.isfinite(ahead) & (ahead > 0.0) & (labels >= 0))
    if len(idx) == 0:
        return 0
    thr = np.array([speed_action(speed[i], min(target_speed(turn[i]),
                                               light_cap(int(phase[i]), ahead[i] - LIGHT_STOP_BEFORE_M, speed[i])))
                    for i in idx])
    side = np.sign([ACTIONS[int(a)][1] for a in labels[idx]])
    steer = np.where(side > 0, RIGHT, np.where(side < 0, LEFT, 0))
    new = combine(thr, steer)
    full_lock = np.isin(labels[idx], (3, 4, 8, 9)) & np.isin(thr, (0, 1, 2))
    new[full_lock & (thr == 0)] = np.where(side[full_lock & (thr == 0)] > 0, 3, 4)
    new[full_lock & (thr > 0)] = np.where(side[full_lock & (thr > 0)] > 0, 8, 9)
    changed = new != labels[idx]
    labels[idx] = new
    return int(changed.sum())


RAY_SLICE = slice(KINEMATIC_FEATURE_NAMES.index(RAY_FEATURE_NAMES[0]),
                  KINEMATIC_FEATURE_NAMES.index(RAY_FEATURE_NAMES[-1]) + 1)


def binary_rays_to_unknown_distance(data: dict) -> int:
    """Recordings from before the lidar distances (2026-12-18) hold blocked (0) / clear (1)
    rays; the live inputs are now hit fractions (0 = at the sensor, 1 = clear). A blocked
    ray hit somewhere along its range: 0.5, the mean, so old data does not teach that
    every obstacle is touching the car. Returns how many values changed."""
    if str(data.get("ray_encoding", "binary")) == "distance":
        return 0
    obs = np.array(data["obs"], dtype=np.float32, copy=True)
    rays = obs[:, RAY_SLICE]
    blocked = rays == 0.0
    rays[blocked] = 0.5
    obs[:, RAY_SLICE] = rays
    data["obs"] = obs
    return int(blocked.sum())


def load(paths: list[str], light_weight: float = 1.0,
         unseen_red: bool = False, unseen_green: bool = False, mistake_weight: float = 1.0,
         file_weights: tuple[tuple[str, float], ...] = (), road_map=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict]:
    """Observations, labels, episode ids, steering sign and the raw arrays augmentation needs."""
    from .relabel import add_light_features, fill_map_features   # recordings with stored detector output: current LightMemory
    expected = compute_schema_fingerprint(use_camera=False)
    obs_all, act_all, ep_all, offset, signs = [], [], [], 0, []
    aux_all = {k: [] for k in ("throttle", "speed", "step_w") + TEACHER_KEYS}
    for path in paths:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        add_light_features(data)                  # to the current schema (by column name)
        if str(data["schema_fingerprint"]) != expected:
            raise ValueError(f"{path}: recorded with a different observation schema; rebuild it with "
                             "python -m src.gta_sa.record_autopilot --migrate <file> --paths-dir <game>/data/Paths")
        binary_rays_to_unknown_distance(data)
        if road_map is not None:
            print(f"[bc] {path}: road-map inputs filled on {fill_map_features(data, road_map)} of {len(data['obs'])} steps", flush=True)
        obs_all.append(data["obs"])
        if "labelled" in data:          # DAgger data (teacher_drive): labels given, -1 = none
            labels = data["labels"].astype(np.int64)
            held = hold_at_red(data, labels)
            if held:
                print(f"[bc] {path}: {held} labels at red / amber lights re-derived with the current light rule")
            if unseen_red:
                print(f"[bc] {path}: dropped {mask_unseen_red(data, labels)} accelerating labels at unknown reds")
            if unseen_green:
                print(f"[bc] {path}: held {hold_unseen_green(data, labels)} go-labels at greens the camera has not seen")
            act_all.append(labels)
            aux_all["throttle"].append(data["throttle_label"].astype(np.int64))
        else:
            sign = steer_right_sign(data)
            signs.append(sign)
            act_all.append(label_actions(data, sign))
            aux_all["throttle"].append(throttle_labels(data))
        aux_all["speed"].append(np.nan_to_num(data["speed"]))
        step_w = light_step_weights(data, light_weight)
        if "labelled" in data and light_weight != 1.0:
            # Setting off: standing still with a "go" label. Rare next to the long waits
            # at red lights, and without them the policy never pulled away once it had
            # stopped (v9 round 1, 2026-11-29: stuck in 17 of 30 junction runs).
            standing = np.nan_to_num(data["speed"]) < 0.5
            step_w[standing & np.isin(act_all[-1], GO_ACTIONS)] = light_weight
        if "labelled" in data and mistake_weight != 1.0:
            m = mistake_steps(data, act_all[-1])
            step_w[m] = np.maximum(step_w[m], mistake_weight)
            print(f"[bc] {path}: {int(m.sum())} policy mistakes weighted x{mistake_weight:g}")
        for pattern, w in file_weights:
            if fnmatch.fnmatch(Path(path).as_posix(), pattern):
                step_w = step_w * w
                print(f"[bc] {path}: all steps weighted x{w:g} ({pattern})")
        aux_all["step_w"].append(step_w)
        for k in TEACHER_KEYS:
            aux_all[k].append(data[k] if k in data else np.full(len(data["obs"]), np.nan, np.float32))
        ep_all.append(data["episode_id"] + offset)
        offset = int(ep_all[-1].max()) + 1
    if not signs:
        signs.append(-1.0)
    if len(set(signs)) > 1:
        raise ValueError(f"steering sign differs between datasets: {signs}")
    aux = {k: np.concatenate(v) for k, v in aux_all.items()}
    return np.concatenate(obs_all), np.concatenate(act_all), np.concatenate(ep_all), signs[0], aux


def augment(obs: np.ndarray, act: np.ndarray, aux: dict, window: np.ndarray,
            shift_m: float, heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """A window as if the car sat ``shift_m`` further left and ``heading_deg`` further clockwise.

    Only the lane features move (rays are left as recorded); steering labels are
    recomputed by the teacher, pedals stay the expert's. Windows that leave the
    mapped lane at any frame are returned unchanged.
    """
    o, a = obs[window].copy(), act[window].copy()
    lane_err = aux["lane_err_m"][window]
    if np.isnan(lane_err).any():
        return o, a
    lane_err = lane_err + shift_m
    dir_err = aux["dir_err_deg"][window] + heading_deg
    o[:, _LANE_ERR] = np.clip(lane_err / LANE_ERR_NORM_M, -1.0, 1.0)
    left = o[:, _ROAD_LEFT] * 10.0 + shift_m
    o[:, _ROAD_LEFT] = np.clip(left / 10.0, -1.0, 1.0)
    o[:, _DIR_ERR] = np.clip(dir_err / DIR_ERR_NORM_DEG, -1.0, 1.0)
    o[:, _EDGES:_EDGES + 4] = [road_edge_features(float(v)) for v in left]
    steer = teacher_steer(lane_err, dir_err, aux["speed"][window],
                          aux["yaw_rate_dps"][window], aux["turn_ahead_deg"][window])
    keep = steer == 2
    new = combine(aux["throttle"][window], np.where(keep, 0, steer))
    return o, np.where(keep, a, new)


def segment(episodes: np.ndarray, max_len: int = SEGMENT_FRAMES) -> np.ndarray:
    """Renumber episodes so none is longer than ``max_len`` consecutive frames."""
    out = np.empty_like(episodes)
    seg, run = 0, 0
    for i in range(len(episodes)):
        if i > 0 and (episodes[i] != episodes[i - 1] or run >= max_len):
            seg, run = seg + 1, 0
        out[i] = seg
        run += 1
    return out


def chunks(episodes: np.ndarray, seq_len: int, min_len: int = 8) -> list[np.ndarray]:
    """Index windows of up to ``seq_len`` consecutive frames inside one episode."""
    out = []
    for ep in np.unique(episodes):
        idx = np.flatnonzero(episodes == ep)
        for start in range(0, len(idx), seq_len):
            window = idx[start:start + seq_len]
            if len(window) >= min_len:
                out.append(window)
    return out


class _SpacesEnv(gym.Env):
    """Only carries the observation/action spaces needed to build the model."""
    observation_space = spaces.Box(low=-1.0, high=1.0, shape=(KINEMATIC_DIMS,), dtype=np.float32)
    action_space = spaces.Discrete(len(ACTIONS))

    def reset(self, *, seed=None, options=None):
        return np.zeros(KINEMATIC_DIMS, dtype=np.float32), {}

    def step(self, action):  # pragma: no cover - never stepped
        raise RuntimeError("spaces-only environment")


def make_model(lr: float):
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    # Same architecture as a fresh kinematic model in train_rl.
    return RecurrentPPO("MlpLstmPolicy", DummyVecEnv([_SpacesEnv]), learning_rate=lr,
                        n_steps=128, batch_size=64, n_epochs=4, verbose=0,
                        policy_kwargs={"lstm_hidden_size": 128, "enable_critic_lstm": True})


def _batch(policy, obs, act, windows, device, aux=None, rng=None, aug_fraction=0.0, map_dropout=0.0):
    from sb3_contrib.common.recurrent.type_aliases import RNNStates
    length = max(len(w) for w in windows)
    n = len(windows)
    o = np.zeros((n, length, obs.shape[1]), dtype=np.float32)
    a = np.zeros((n, length), dtype=np.int64)
    mask = np.zeros((n, length), dtype=np.float32)
    step_w = np.zeros((n, length), dtype=np.float32)
    for i, w in enumerate(windows):
        if aux is not None and rng is not None and rng.random() < aug_fraction:
            wo, wa = augment(obs, act, aux, w, rng.uniform(-AUG_SHIFT_M, AUG_SHIFT_M),
                             rng.uniform(-AUG_HEADING_DEG, AUG_HEADING_DEG))
        else:
            wo, wa = obs[w], act[w]
        # map dropout: this sequence without the road map's lane features (camera only)
        if map_dropout >= 1.0 or (map_dropout > 0.0 and rng is not None and rng.random() < map_dropout):
            wo = hide_map_lane_features(wo)
        o[i, :len(w)], a[i, :len(w)], mask[i, :len(w)] = wo, np.maximum(wa, 0), wa >= 0
        step_w[i, :len(w)] = aux["step_w"][w] if aux is not None and "step_w" in aux else 1.0
    starts = np.zeros((n, length), dtype=np.float32)
    starts[:, 0] = 1.0
    hidden = policy.lstm_actor.hidden_size
    layers = policy.lstm_actor.num_layers
    zeros = lambda: (torch.zeros(layers, n, hidden, device=device), torch.zeros(layers, n, hidden, device=device))
    states = RNNStates(pi=zeros(), vf=zeros())
    t = lambda x: torch.as_tensor(x.reshape(n * length, *x.shape[2:]), device=device)
    return (t(o), t(a), t(starts), torch.as_tensor(mask.reshape(-1), device=device), states,
            torch.as_tensor(step_w.reshape(-1), device=device))


def zero_map_input_weights(policy) -> int:
    """Warm start of a map-localised policy from a camera-only one: the map inputs were always 0
    there, so their weights are still random. Start them at 0 = the old policy's behaviour."""
    columns = [KINEMATIC_FEATURE_NAMES.index(k) for k in MAP_DERIVED_FEATURE_NAMES + ("map_available",)]
    n = 0
    with torch.no_grad():
        for name, p in policy.named_parameters():
            if p.dim() == 2 and p.shape[1] == len(KINEMATIC_FEATURE_NAMES):
                p[:, columns] = 0.0
                n += 1
                print(f"[bc] map inputs start at zero weight in {name}")
    return n


def train(paths: list[str], output: str, epochs: int = 30, seq_len: int = 32, batch_seqs: int = 32,
          lr: float = 3e-4, val_fraction: float = 0.15, seed: int = 0,
          aug_fraction: float = AUG_FRACTION, light_weight: float = 1.0,
          unseen_red: bool = False, map_dropout: float = 0.0, real_world: bool = False,
          unseen_green: bool = False, mistake_weight: float = 1.0,
          file_weights: tuple[tuple[str, float], ...] = (), init: str | None = None,
          hd_map: str | None = None, zero_map_inputs: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    if hd_map and real_world:
        raise ValueError("--hd-map gives the policy the road map, --real-world hides it: pick one")
    road_map = None
    if hd_map:
        from .road_graph import NaviMap
        road_map = NaviMap.load(Path(hd_map))
    obs, act, episodes, sign, aux = load(paths, light_weight, unseen_red, unseen_green, mistake_weight,
                                         file_weights, road_map)
    if real_world:
        # camera + lidar + car state + sat-nav only: nothing from the road map
        obs = hide_map_lane_features(obs)
        print("[bc] real-world inputs: road-map features hidden")
    episodes = segment(episodes)
    ep_ids = np.unique(episodes)
    rng.shuffle(ep_ids)
    n_val = max(1, int(round(len(ep_ids) * val_fraction))) if len(ep_ids) > 1 else 0
    val_eps = set(ep_ids[:n_val].tolist())
    train_w = [w for w in chunks(episodes, seq_len) if episodes[w[0]] not in val_eps]
    val_w = [w for w in chunks(episodes, seq_len) if episodes[w[0]] in val_eps]
    if not train_w:
        raise ValueError("dataset too small: no training sequences")

    counts = np.bincount(act[act >= 0], minlength=len(ACTIONS)).astype(np.float64)
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    weights = weights / (weights[counts > 0].mean() if np.any(counts > 0) else 1.0)
    model = make_model(lr)
    if init:
        # warm start (2026-12-18): go on from the previous round's weights; a fresh
        # 25-epoch run took ~50 min of a DAgger round
        model.set_parameters(init, exact_match=True, device="cpu")
        print(f"[bc] starting from {init}")
        if zero_map_inputs:
            zero_map_input_weights(model.policy)
    policy, device = model.policy, model.device
    policy.set_training_mode(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    w_t = torch.as_tensor(weights, dtype=torch.float32, device=device)

    def run(windows, learn: bool, camera_only: bool = False):
        total, correct, frames = 0.0, 0, 0
        order = rng.permutation(len(windows)) if learn else np.arange(len(windows))
        for i in range(0, len(order), batch_seqs):
            o, a, s, m, states, sw = _batch(policy, obs, act, [windows[j] for j in order[i:i + batch_seqs]],
                                            device, aux, rng if learn else None, aug_fraction,
                                            1.0 if camera_only else (map_dropout if learn else 0.0))
            with torch.set_grad_enabled(learn):
                _, log_prob, entropy = policy.evaluate_actions(o, a, states, s)
                w = w_t[a] * m * sw
                loss = -(w * log_prob).sum() / w.sum() - 0.01 * (entropy * m).sum() / m.sum()
                if learn:
                    if not torch.isfinite(loss):   # e.g. a batch with every step masked
                        continue
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                else:
                    dist, _ = policy.get_distribution(o, states.pi, s)
                    pred = dist.distribution.probs.argmax(dim=1)
                    correct += int(((pred == a).float() * m).sum())
            total += float(loss.detach()) * float(m.sum())
            frames += int(m.sum())
        return total / max(1, frames), correct / max(1, frames)

    best, history = float("inf"), []
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    latest = out.parent / f"{out.stem}_latest"
    for epoch in range(1, epochs + 1):
        train_loss, _ = run(train_w, learn=True)
        val_loss, val_acc = run(val_w, learn=False) if val_w else (train_loss, float("nan"))
        cam = run(val_w, learn=False, camera_only=True) if val_w and map_dropout > 0 else None
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc,
                        "camera_only_val_loss": cam[0] if cam else None,
                        "camera_only_val_accuracy": cam[1] if cam else None})
        print(f"[bc] epoch {epoch:2d}: train loss {train_loss:.3f}  val loss {val_loss:.3f}  val accuracy {val_acc:.1%}"
              + (f"  camera-only val loss {cam[0]:.3f} accuracy {cam[1]:.1%}" if cam else ""))
        if val_loss < best:
            best = val_loss
            model.save(str(latest))
    schema = {"schema_fingerprint": compute_schema_fingerprint(use_camera=False), "use_camera": False,
              "schema": compute_sensor_schema(use_camera=False)}
    (out.parent / f"{out.stem}_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    report = {
        "datasets": paths, "frames": int(len(act)), "episodes": int(len(ep_ids)),
        "steer_right_sign": sign, "action_counts": counts.astype(int).tolist(),
        "class_weights": weights.round(3).tolist(), "best_val_loss": best, "history": history,
        "model": str(latest) + ".zip",
    }
    (out.parent / f"{out.stem}_bc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", required=True, help="autopilot .npz files (globs allowed)")
    parser.add_argument("--output", default="models/gta_sa_ppo_v3",
                        help="model base path; writes <output>_latest.zip for train_rl to resume")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--real-world", action="store_true",
                        help="train on what a real car has: camera, lidar rays, car state, sat-nav; no road map")
    parser.add_argument("--hd-map", metavar="PATHS_DIR", default=None,
                        help="map-localised mode: fill the road-map inputs of the recordings from their poses "
                             "(<game>/data/Paths); drive such a model without --real-world")
    parser.add_argument("--zero-map-inputs", action="store_true",
                        help="with --init: the start model never saw the map inputs (camera-only), start their "
                             "weights at 0. NOT when going on from a map-localised model")
    parser.add_argument("--map-dropout", type=float, default=0.0,
                        help="share of training sequences without the road map's lane features "
                             "(the policy learns to drive by the lane camera alone)")
    parser.add_argument("--mask-unseen-red", action="store_true",
                        help="drop accelerating labels where the camera remembers a red but the teacher knows no light")
    parser.add_argument("--hold-unseen-green", action="store_true",
                        help="hold (no throttle) where the teacher sets off at a green the camera has not seen")
    parser.add_argument("--light-weight", type=float, default=1.0,
                        help="loss weight of light-decision steps (red/amber ahead, detector false lights)")
    parser.add_argument("--mistake-weight", type=float, default=1.0,
                        help="loss weight of DAgger steps where the policy steered / accelerated against the teacher")
    parser.add_argument("--file-weight", action="append", default=[], metavar="PATTERN=W",
                        help="multiply the loss weight of every step in recordings matching PATTERN (fnmatch on "
                             "the path), e.g. 'data/v11/v11_[4-9]*=3' for the dash-camera rounds; repeatable")
    parser.add_argument("--init", default=None, help="start from this model's weights (warm start)")
    parser.add_argument("--augment", type=float, default=AUG_FRACTION,
                        help="share of training windows shifted / rotated and relabelled by the teacher")
    args = parser.parse_args()
    paths = sorted({p for pattern in args.data for p in glob.glob(pattern)})
    if not paths:
        parser.error("no dataset files match --data")
    latest = Path(args.output).parent / f"{Path(args.output).stem}_latest.zip"
    if latest.exists():
        parser.error(f"{latest} already exists; move it away or pass a different --output")
    report = train(paths, args.output, epochs=args.epochs, seq_len=args.seq_len, lr=args.lr,
                   aug_fraction=args.augment, light_weight=args.light_weight,
                   unseen_red=args.mask_unseen_red, map_dropout=args.map_dropout, real_world=args.real_world,
                   unseen_green=args.hold_unseen_green, mistake_weight=args.mistake_weight, hd_map=args.hd_map,
                   zero_map_inputs=args.zero_map_inputs,
                   file_weights=tuple((p.rsplit("=", 1)[0], float(p.rsplit("=", 1)[1])) for p in args.file_weight),
                   init=args.init)
    names = ["coast", "gentle", "cruise", "right", "left", "brake", "fwd-right", "fwd-left"]
    print("[bc] expert actions:", ", ".join(f"{n} {c}" for n, c in zip(names, report["action_counts"])))
    print(f"[bc] saved {report['model']}; train_rl resumes it with the same --output")


if __name__ == "__main__":
    main()

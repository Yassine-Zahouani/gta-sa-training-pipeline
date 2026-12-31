"""Distance to the next traffic light from the ROAD camera (2026-12-13).

The dash-camera light detector sees lamps a few pixels wide and cannot judge their
distance (neither v6 nor v7 could: ~15 m at any range), so a policy fed its distance
brakes at the wrong moment. The road camera sees what a driver judges it by: the
stop line, the crosswalk and the junction opening up, all large in the image. This
CNN (the lane network's layout-keeping design) reads a road frame and estimates the
distance along the road to the next light point, capped at DIST_CAP_M ("no light
near"). Labels: tools/label_junction_distance.py -> <frames dir>/junction.csv.

Live, its estimate replaces the light detector's distance in the light features
(same input slot, no schema change); the light detector still says which colour.

usage:
    python -m src.gta_sa.junction_detector train --frames DIR@N [DIR@N ...] --model OUT.pt
    python -m src.gta_sa.junction_detector eval --frames DIR --model M.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .lane_detector import jitter, load_frames, split_by_location, to_tensor

DIST_CAP_M = 60.0
NEAR_M = 25.0            # the zone where braking decisions happen: picks the best epoch
BANDS = ((0, 8), (8, 14), (14, 18), (18, 22), (22, 28), (28, 40), (40, 60.1))
# v2 (2026-12-13): distance classes instead of one regressed number. Beyond ~20 m the road
# camera cannot see the junction, so a regression hedged to ~35 m everywhere and overfit
# the training roads (v1: val near-zone error 33 m after 5 epochs). Classes let it say
# "far / can't tell" without dragging the near estimates; the output is the expected
# distance over the class centres, so callers still get metres.
# v3 (2026-12-13): the target is the distance to the next JUNCTION (node of 3+ links),
# lights or not. v1/v2 learned the distance to the next LIGHT, and 60% of frames
# approaching a junction had none, so the same crosswalk was labelled "near" at one
# junction and "far" at the next. Which junction has a light is the light detector's
# job. The teacher waits ~18 m before the junction node (light point ~7 m before it).
TARGET = "junction_m"
CLASS_EDGES = (8.0, 14.0, 18.0, 22.0, 28.0, 40.0)
CLASS_CENTRES = (5.0, 11.0, 16.0, 20.0, 25.0, 34.0, DIST_CAP_M)
STILL_MPS = 1.0           # waiting at a red: hundreds of identical frames; keep every STILL_EVERY-th
STILL_EVERY = 10


class JunctionNet(nn.Module):
    """Same layout-keeping CNN as LaneNet (its trained features are the starting point),
    a distance-class head; forward() gives the expected distance / DIST_CAP_M."""

    def __init__(self, height: int = 96, width: int = 160, motion: bool = False):
        super().__init__()
        self.motion = motion

        def block(cin, cout, k=3):
            return nn.Sequential(nn.Conv2d(cin, cout, k, stride=2, padding=k // 2),
                                 nn.GroupNorm(8, cout), nn.ReLU(inplace=True))

        cin = 6 if motion else 3
        self.features = nn.Sequential(block(cin, 24, 5), block(24, 32), block(32, 48), block(48, 64),
                                      nn.Conv2d(64, 32, 1), nn.ReLU(inplace=True))
        with torch.no_grad():
            n = self.features(torch.zeros(1, cin, height, width)).numel()
        n_extra = len(MOTION_SCALARS) if motion else 0
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(n + n_extra, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(128, len(CLASS_CENTRES)))
        self.register_buffer("centres", torch.tensor(CLASS_CENTRES) / DIST_CAP_M)

    def logits(self, x, extra=None):
        f = self.features(x).flatten(1)
        if self.motion:
            f = torch.cat([f, extra], dim=1)
        return self.head(f)

    def forward(self, x, extra=None):
        return torch.softmax(self.logits(x, extra), dim=1) @ self.centres


# --- motion input (v5, 2026-12-18) -------------------------------------------------
# One frame cannot tell a stop line 3 m away from one 25 m away (v4 read 23-27 m at
# 2-8 m: red runs). Two frames can: between them the car moved a known distance, and
# the nearer a thing is the further it slides down the image (motion parallax). Input:
# the current frame, its difference from the frame PAIR_MS earlier, and the distance
# travelled between them and the speed. No earlier frame (start, standing): the
# difference is zero and the distance 0, and the net falls back to appearance.
MOTION_SCALARS = ("travelled_m", "speed_mps")
TRAVEL_NORM_M = 4.0
SPEED_NORM_MPS = 20.0
PAIR_MS = 200.0            # wanted gap; accepted PAIR_MIN_MS..PAIR_MAX_MS
PAIR_MIN_MS, PAIR_MAX_MS = 100.0, 400.0
NO_PAIR_P = 0.1            # training: share of samples shown without the earlier frame


def motion_tensor(cur: np.ndarray, prev: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 current and earlier frames -> (N, 6, H, W): current, difference."""
    c = to_tensor(cur)
    return torch.cat([c, c - to_tensor(prev)], dim=1)


def motion_scalars(travelled_m, speed_mps) -> torch.Tensor:
    t = np.asarray(travelled_m, np.float32) / TRAVEL_NORM_M
    v = np.asarray(speed_mps, np.float32) / SPEED_NORM_MPS
    return torch.as_tensor(np.stack([np.clip(t, 0, 2), np.clip(v, 0, 2)], axis=1))


def load(frames, every: int = 1, min_brightness: float = 50.0):
    """Rows, images and distances (m, capped) of frames that have a junction.csv label."""
    rows, imgs, _ = load_frames(frames, every, min_brightness)
    labels: dict[str, str] = {}
    for d in {str(Path(r["path"]).parent) for r in rows}:
        f = Path(d) / "junction.csv"
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                labels[str(Path(d) / r["file"])] = r.get(TARGET, "")
    keep, still = [], 0
    for i, r in enumerate(rows):
        if labels.get(str(Path(r["path"])), "") == "":
            continue
        if float(r.get("speed") or 0.0) < STILL_MPS:
            still += 1
            if still % STILL_EVERY:
                continue
        keep.append(i)
    rows = [rows[i] for i in keep]
    d = np.array([min(DIST_CAP_M, float(labels[str(Path(r["path"]))])) for r in rows], dtype=np.float32)
    print(f"[junction] {len(rows)} labelled frames, {int((d < DIST_CAP_M).sum())} with a light ahead", flush=True)
    return rows, imgs[keep], d


def predict(model: JunctionNet, imgs: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            out.append(model(to_tensor(imgs[i:i + batch])).numpy())
    return np.concatenate(out) * DIST_CAP_M if out else np.zeros(0, np.float32)


def evaluate(model: JunctionNet, imgs: np.ndarray, d: np.ndarray) -> dict:
    """Errors overall and per true-distance band; 'near' = within 17 m (stop-line zone)."""
    p = predict(model, imgs)
    out = {"frames": int(len(d)), "mae_m": round(float(np.mean(np.abs(p - d))), 2),
           "corr": round(float(np.corrcoef(p, d)[0, 1]), 3) if np.std(d) > 0 else None}
    near_t, near_p = d < 22.0, p < 22.0
    out["near_recall"] = round(float(np.mean(near_p[near_t])), 3) if near_t.any() else None
    out["near_precision"] = round(float(np.mean(near_t[near_p])), 3) if near_p.any() else None
    out["bands"] = {}
    for lo, hi in BANDS:
        k = (d >= lo) & (d < hi)
        if k.any():
            out["bands"][f"{lo}-{hi:g}"] = {"n": int(k.sum()), "pred_median": round(float(np.median(p[k])), 1),
                                            "mae_m": round(float(np.mean(np.abs(p[k] - d[k]))), 1)}
    return out


def train(frames, model_path: Path, epochs: int = 15, batch: int = 64, lr: float = 1e-3, seed: int = 0,
          min_brightness: float = 50.0, init_lane: str = "") -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows, imgs, d = load(frames, 1, min_brightness)
    tr, va, te = split_by_location(rows)
    cls = np.digitize(d, CLASS_EDGES)
    counts = np.bincount(cls[tr], minlength=len(CLASS_CENTRES)).astype(np.float64)
    class_w = torch.as_tensor((counts.sum() / np.maximum(counts, 1.0) / len(counts)) ** 0.5, dtype=torch.float32)
    y = torch.as_tensor(cls, dtype=torch.long)
    print(f"[junction] train frames per class {counts.astype(int).tolist()}", flush=True)
    model = JunctionNet(*imgs.shape[1:3])
    if init_lane:
        lane = torch.load(init_lane, map_location="cpu", weights_only=False)["state_dict"]
        model.features.load_state_dict({k[len("features."):]: v for k, v in lane.items() if k.startswith("features.")})
        print(f"[junction] features start from {init_lane}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = rng.permutation(tr)
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            x = jitter(to_tensor(imgs[idx]), rng)
            loss = nn.functional.cross_entropy(model.logits(x), y[idx], weight=class_w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        sched.step()
        m = evaluate(model, imgs[va], d[va])
        near = [b["mae_m"] for k2, b in m["bands"].items() if float(k2.split("-")[0]) < NEAR_M]
        near_mae = float(np.mean(near)) if near else m["mae_m"]      # no near frames in val: overall
        print(f"[junction] epoch {ep:2d}: loss {np.mean(losses):.4f}  val MAE {m['mae_m']} m, near-zone MAE "
              f"{near_mae:.1f} m, corr {m['corr']}, near recall {m['near_recall']} ({time.time() - t0:.0f} s)",
              flush=True)
        if near_mae < best:
            best, best_state = near_mae, {k2: v.clone() for k2, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "shape": list(imgs.shape[1:3]), "dist_cap_m": DIST_CAP_M},
               model_path)
    report = {"model": str(model_path), "train_frames": int(len(tr)), "val": evaluate(model, imgs[va], d[va]),
              "test_unseen_roads": evaluate(model, imgs[te], d[te])}
    model_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def frame_cache(d: Path, files: list[str]) -> np.ndarray:
    """Decoded frames of ``files`` in directory ``d`` as a uint8 memmap (N, H, W, 3) kept on
    disk next to them (_cache_u8.npy): 170k frames would not fit in RAM with the game."""
    from PIL import Image
    path, index = d / "_cache_u8.npy", d / "_cache_files.txt"
    if path.exists() and index.exists() and index.read_text(encoding="utf-8").split("\n") == files:
        return np.load(path, mmap_mode="r")
    shape = np.asarray(Image.open(d / files[0]).convert("RGB")).shape
    tmp = d / "_cache_u8.partial.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(files),) + shape)
    t0 = time.time()
    for i, f in enumerate(files):
        arr[i] = np.asarray(Image.open(d / f).convert("RGB"))
        if i % 20000 == 0:
            print(f"[junction] caching {d.name}: {i}/{len(files)} ({time.time() - t0:.0f} s)", flush=True)
    arr.flush()
    del arr
    tmp.replace(path)
    index.write_text("\n".join(files), encoding="utf-8")
    return np.load(path, mmap_mode="r")


class MotionSet:
    """Labelled frames for the motion model: for frame i, ``imgs[cur[i]]`` and its pair
    ``imgs[prev[i]]`` (itself when none), metres travelled between them, speed, distance."""

    def __init__(self, frames, min_brightness: float = 50.0):
        from collections import defaultdict
        self.blocks, rows, cur, prev, trav, speed, dist = [], [], [], [], [], [], []
        base = 0
        for spec in ([frames] if isinstance(frames, (str, Path)) else frames):
            spec = str(spec)
            d, every = (spec.rsplit("@", 1)[0], int(spec.rsplit("@", 1)[1])) if "@" in spec else (spec, 1)
            d = Path(d)
            present = set(__import__("os").listdir(d))
            all_rows = [r for r in csv.DictReader(open(d / "labels.csv", encoding="utf-8")) if r["file"] in present]
            files = [r["file"] for r in all_rows]
            imgs = frame_cache(d, files)
            self.blocks.append((base, imgs))
            labels = {}
            if (d / "junction.csv").exists():
                labels = {r["file"]: r.get(TARGET, "") for r in csv.DictReader(open(d / "junction.csv", encoding="utf-8"))}
            episodes = defaultdict(list)
            for i, r in enumerate(all_rows):
                episodes[(r["session"], r["episode"])].append(i)
            pair = {}
            for idx in episodes.values():
                idx.sort(key=lambda i: int(all_rows[i]["step"]))
                for a, b in zip(idx, idx[1:]):
                    dt = float(all_rows[b]["camera_unix_ms"]) - float(all_rows[a]["camera_unix_ms"])
                    if PAIR_MIN_MS <= dt <= PAIR_MAX_MS:
                        v = 0.5 * (float(all_rows[a]["speed"]) + float(all_rows[b]["speed"]))
                        pair[b] = (a, v * dt / 1000.0)
            loc = {k: [] for k in ("rows", "cur", "prev", "trav", "speed", "dist")}
            still = 0
            for i, r in enumerate(all_rows):
                if labels.get(r["file"], "") == "":
                    continue
                if float(r.get("speed") or 0.0) < STILL_MPS:
                    still += 1
                    if still % STILL_EVERY:
                        continue
                p, t = pair.get(i, (i, 0.0))
                loc["rows"].append(dict(r, path=str(d / r["file"])))
                loc["cur"].append(base + i), loc["prev"].append(base + p), loc["trav"].append(t)
                loc["speed"].append(float(r.get("speed") or 0.0))
                loc["dist"].append(min(DIST_CAP_M, float(labels[r["file"]])))
            loc = {k: v[::every] for k, v in loc.items()}
            rows += loc["rows"]; cur += loc["cur"]; prev += loc["prev"]
            trav += loc["trav"]; speed += loc["speed"]; dist += loc["dist"]
            print(f"[junction] {d}: {len(all_rows)} frames, {len(loc['cur'])} labelled used (every {every}), "
                  f"{sum(1 for a, b in zip(loc['cur'], loc['prev']) if a != b)} with an earlier frame", flush=True)
            base += len(files)
        self.rows = rows
        self.cur, self.prev = np.array(cur), np.array(prev)
        self.trav, self.speed = np.array(trav, np.float32), np.array(speed, np.float32)
        self.d = np.array(dist, np.float32)
        if min_brightness > 0:
            from .lane_detector import DARK_ROWS
            bright = np.zeros(len(self.cur), bool)
            for k in range(0, len(self.cur), 2048):
                bright[k:k + 2048] = self.get(self.cur[k:k + 2048])[:, :DARK_ROWS].mean(axis=(1, 2, 3)) >= min_brightness
            print(f"[junction] dropped {int((~bright).sum())} dark frames", flush=True)
            self.select(np.flatnonzero(bright))

    def select(self, keep: np.ndarray) -> None:
        self.rows = [self.rows[i] for i in keep]
        for k in ("cur", "prev", "trav", "speed", "d"):
            setattr(self, k, getattr(self, k)[keep])

    def get(self, global_idx: np.ndarray) -> np.ndarray:
        out = None
        for base, imgs in self.blocks:
            m = (global_idx >= base) & (global_idx < base + len(imgs))
            if m.any():
                if out is None:
                    out = np.empty((len(global_idx),) + imgs.shape[1:], np.uint8)
                local = global_idx[m] - base
                order = np.argsort(local)
                got = imgs[local[order]]
                tmp = np.empty_like(got)
                tmp[order] = got
                out[m] = tmp
        return out

    def batch(self, idx: np.ndarray, rng: Optional[np.random.Generator] = None):
        cur, prev = self.get(self.cur[idx]), self.get(self.prev[idx])
        trav = self.trav[idx].copy()
        if rng is not None:                       # sometimes no earlier frame, as at a start
            drop = rng.random(len(idx)) < NO_PAIR_P
            prev[drop], trav[drop] = cur[drop], 0.0
        return cur, prev, trav, self.speed[idx]


def pair_jitter(cur: torch.Tensor, prev: torch.Tensor, rng: np.random.Generator):
    """lane_detector.jitter with the SAME colour change and shift for both frames."""
    state = rng.bit_generator.state
    a = jitter(cur, rng)
    rng.bit_generator.state = state
    return a, jitter(prev, rng)


def predict_motion(model: JunctionNet, data: MotionSet, idx: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(idx), batch):
            cur, prev, trav, speed = data.batch(idx[k:k + batch])
            out.append(model(motion_tensor(cur, prev), motion_scalars(trav, speed)).numpy())
    return np.concatenate(out) * DIST_CAP_M if out else np.zeros(0, np.float32)


def evaluate_pred(p: np.ndarray, d: np.ndarray) -> dict:
    out = {"frames": int(len(d)), "mae_m": round(float(np.mean(np.abs(p - d))), 2),
           "corr": round(float(np.corrcoef(p, d)[0, 1]), 3) if np.std(d) > 0 else None}
    near_t, near_p = d < 22.0, p < 22.0
    out["near_recall"] = round(float(np.mean(near_p[near_t])), 3) if near_t.any() else None
    out["near_precision"] = round(float(np.mean(near_t[near_p])), 3) if near_p.any() else None
    out["bands"] = {}
    for lo, hi in BANDS:
        k = (d >= lo) & (d < hi)
        if k.any():
            out["bands"][f"{lo}-{hi:g}"] = {"n": int(k.sum()), "pred_median": round(float(np.median(p[k])), 1),
                                            "mae_m": round(float(np.mean(np.abs(p[k] - d[k]))), 1)}
    return out


def near_zone_mae(m: dict) -> float:
    near = [b["mae_m"] for k, b in m["bands"].items() if float(k.split("-")[0]) < NEAR_M]
    return float(np.mean(near)) if near else m["mae_m"]


def train_motion(frames, model_path: Path, epochs: int = 15, batch: int = 64, lr: float = 1e-3, seed: int = 0,
                 min_brightness: float = 50.0, init_lane: str = "", epoch_samples: int = 40000) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = MotionSet(frames, min_brightness)
    tr, va, te = split_by_location(data.rows)
    cls = np.digitize(data.d, CLASS_EDGES)
    counts = np.bincount(cls[tr], minlength=len(CLASS_CENTRES)).astype(np.float64)
    class_w = torch.as_tensor((counts.sum() / np.maximum(counts, 1.0) / len(counts)) ** 0.5, dtype=torch.float32)
    y = torch.as_tensor(cls, dtype=torch.long)
    print(f"[junction] motion model: {len(tr)} train / {len(va)} val / {len(te)} test frames; "
          f"train per class {counts.astype(int).tolist()}", flush=True)
    shape = data.get(data.cur[:1]).shape[1:3]
    model = JunctionNet(*shape, motion=True)
    if init_lane:
        lane = torch.load(init_lane, map_location="cpu", weights_only=False)["state_dict"]
        own = model.features.state_dict()
        for k, v in lane.items():
            if not k.startswith("features."):
                continue
            k = k[len("features."):]
            if own[k].shape == v.shape:
                own[k] = v
            elif k == "0.0.weight":               # first conv: frame channels from the lane net,
                own[k] = torch.zeros_like(own[k])  # difference channels start at zero
                own[k][:, :3] = v
        model.features.load_state_dict(own)
        print(f"[junction] features start from {init_lane}", flush=True)
    va_sub = va if len(va) <= 6000 else np.sort(rng.choice(va, 6000, replace=False))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = rng.permutation(tr)[:epoch_samples]
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            cur, prev, trav, speed = data.batch(idx, rng)
            c, p = pair_jitter(to_tensor(cur), to_tensor(prev), rng)
            x = torch.cat([c, c - p], dim=1)
            loss = nn.functional.cross_entropy(model.logits(x, motion_scalars(trav, speed)), y[idx],
                                               weight=class_w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        sched.step()
        m = evaluate_pred(predict_motion(model, data, va_sub), data.d[va_sub])
        near = near_zone_mae(m)
        print(f"[junction] epoch {ep:2d}: loss {np.mean(losses):.4f}  val MAE {m['mae_m']} m, near-zone MAE "
              f"{near:.1f} m, corr {m['corr']}, near recall {m['near_recall']} ({time.time() - t0:.0f} s)",
              flush=True)
        if near < best:
            best, best_state = near, {k2: v.clone() for k2, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "shape": list(shape), "dist_cap_m": DIST_CAP_M, "motion": True},
                       model_path)
    model.load_state_dict(best_state)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "shape": list(shape), "dist_cap_m": DIST_CAP_M, "motion": True},
               model_path)
    report = {"model": str(model_path), "train_frames": int(len(tr)),
              "val": evaluate_pred(predict_motion(model, data, va), data.d[va]),
              "test_unseen_roads": evaluate_pred(predict_motion(model, data, te), data.d[te])}
    model_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class JunctionDetector:
    """Run time: road frame (H, W, 3) uint8 -> metres to the next junction (DIST_CAP_M = none
    near). A motion model (v5+) also wants the frame's camera time (ms) and the speed; it
    keeps the last second of frames to pair each new one with the one ~PAIR_MS earlier."""

    def __init__(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.motion = bool(ckpt.get("motion", False))
        self.model = JunctionNet(*ckpt.get("shape", (96, 160)), motion=self.motion)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.history: list[tuple[float, np.ndarray, float]] = []      # (ms, frame, speed)

    def reset(self) -> None:
        self.history = []

    def pair(self, unix_ms: float, speed: float) -> tuple[Optional[np.ndarray], float]:
        """The kept frame closest to PAIR_MS before ``unix_ms`` and the metres driven since."""
        best = None
        for t, img, v in self.history:
            age = unix_ms - t
            if PAIR_MIN_MS <= age <= PAIR_MAX_MS and (best is None or abs(age - PAIR_MS) < abs(best[0] - PAIR_MS)):
                best = (age, img, v)
        if best is None:
            return None, 0.0
        return best[1], 0.5 * (best[2] + speed) * best[0] / 1000.0

    @torch.no_grad()
    def __call__(self, img: np.ndarray, unix_ms: Optional[float] = None, speed: float = 0.0) -> float:
        if not self.motion:
            return float(self.model(to_tensor(img[None]))[0]) * DIST_CAP_M
        prev, travelled = (None, 0.0) if unix_ms is None else self.pair(float(unix_ms), float(speed))
        if unix_ms is not None:
            if self.history and (unix_ms - self.history[-1][0] > 1000.0 or unix_ms < self.history[-1][0]):
                self.history = []                     # a pause or a new episode
            if not self.history or unix_ms > self.history[-1][0]:
                self.history.append((float(unix_ms), img.copy(), float(speed)))
            self.history = [h for h in self.history if unix_ms - h[0] <= 1000.0]
        x = motion_tensor(img[None], (img if prev is None else prev)[None])
        return float(self.model(x, motion_scalars([travelled], [speed]))[0]) * DIST_CAP_M


def annotate(data: dict, frames: Path, det: JunctionDetector, batch: int = 256) -> int:
    """Put the road-camera junction distance into a recording's ``light_est_m`` and rebuild
    its light features with LightMemory (as live). Steps without a saved road frame hold
    the episode's last estimate (none yet: DIST_CAP_M). Returns how many frames were read."""
    from PIL import Image
    from .schema import KINEMATIC_FEATURE_NAMES, LIGHT_FEATURE_NAMES, LightMemory
    names = [str(n) for n in data["road_frame"]]
    have = [i for i, n in enumerate(names) if n and (frames / n).exists()]
    est = np.full(len(names), np.nan, np.float64)
    # motion model: pair each saved frame with the episode's previous saved frame when it is
    # PAIR_MIN_MS..PAIR_MAX_MS older (step times from the recording, metres from its speed)
    t_ms = np.asarray(data["timestamp_ms"], np.float64) if "timestamp_ms" in data else None
    spd = np.nan_to_num(np.asarray(data["speed"], np.float64))
    prev_of, trav_of = {}, {}
    if det.motion and t_ms is not None:
        last = None
        for i in have:
            if last is not None and data["episode_id"][last] == data["episode_id"][i]:
                dt = t_ms[i] - t_ms[last]
                if PAIR_MIN_MS <= dt <= PAIR_MAX_MS:
                    prev_of[i], trav_of[i] = last, 0.5 * (spd[i] + spd[last]) * dt / 1000.0
            last = i
    for k in range(0, len(have), batch):
        idx = have[k:k + batch]
        imgs = np.stack([np.asarray(Image.open(frames / names[i]).convert("RGB")) for i in idx])
        with torch.no_grad():
            if det.motion:
                prev = np.stack([np.asarray(Image.open(frames / names[prev_of[i]]).convert("RGB"))
                                 if i in prev_of else imgs[j] for j, i in enumerate(idx)])
                x = motion_tensor(imgs, prev)
                est[idx] = det.model(x, motion_scalars([trav_of.get(i, 0.0) for i in idx], spd[idx])).numpy() * DIST_CAP_M
            else:
                est[idx] = det.model(to_tensor(imgs)).numpy() * DIST_CAP_M
    held, last_ep = DIST_CAP_M, None
    li = KINEMATIC_FEATURE_NAMES.index("light_red")
    obs = np.array(data["obs"], dtype=np.float32, copy=True)
    memory = None
    for i in range(len(names)):
        if data["episode_id"][i] != last_ep:
            held, last_ep, memory = DIST_CAP_M, data["episode_id"][i], LightMemory()
        if np.isfinite(est[i]):
            held = est[i]
        est[i] = held
        obs[i, li:li + len(LIGHT_FEATURE_NAMES)] = memory.update(
            data["light_probs"][i], float(held), float(np.nan_to_num(data["speed"][i])))
    data["obs"], data["light_est_m"] = obs, est
    data["light_dist_source"] = np.array("junction_detector")
    return len(have)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("train", "eval", "annotate"))
    ap.add_argument("--data", nargs="+", default=[], help="annotate: recordings (globs) whose road frames are in --frames")
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--min-brightness", type=float, default=50.0)
    ap.add_argument("--init-lane", default="", help="train: start the features from this lane detector")
    ap.add_argument("--motion", action="store_true", help="train: two-frame motion model (v5)")
    ap.add_argument("--epoch-samples", type=int, default=40000, help="motion training: frames per epoch")
    a = ap.parse_args()
    if a.command == "annotate":
        import glob
        det = JunctionDetector(a.model)
        for path in sorted({p for pattern in a.data for p in glob.glob(pattern)}):
            with np.load(path) as f:
                data = {k: f[k] for k in f.files}
            if "light_probs" not in data or "road_frame" not in data:
                print(f"[skip] {path}: no light probabilities / road frames")
                continue
            n = annotate(data, Path(a.frames[0]), det)
            np.savez_compressed(path, **data)
            print(f"[junction] {path}: {n} of {len(data['obs'])} steps read from road frames")
        return
    if a.command == "train" and a.motion:
        report = train_motion(a.frames, Path(a.model), epochs=a.epochs, min_brightness=a.min_brightness,
                              init_lane=a.init_lane, epoch_samples=a.epoch_samples)
    elif a.command == "train":
        report = train(a.frames, Path(a.model), epochs=a.epochs, min_brightness=a.min_brightness,
                       init_lane=a.init_lane)
    else:          # eval: on the frames' pairs (single-frame models just ignore the earlier frame)
        det = JunctionDetector(a.model)
        data = MotionSet(a.frames, a.min_brightness)
        idx = np.arange(len(data.d))
        if det.motion:
            p = predict_motion(det.model, data, idx)
        else:
            p = np.concatenate([det.model(to_tensor(data.get(data.cur[k:k + 256]))).detach().numpy()
                                for k in range(0, len(idx), 256)]) * DIST_CAP_M
        report = evaluate_pred(p, data.d)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

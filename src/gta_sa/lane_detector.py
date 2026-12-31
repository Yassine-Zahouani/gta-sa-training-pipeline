"""Lane detector: road camera frame -> where the lane and the road go (2026-11-29).

A CNN reads the road feed (the lower part of the screen, ROAD_W x ROAD_H colour,
gtasa_camera.asi) and estimates the lane-keeping features the policy otherwise gets
from the game's road map: offset from the lane centre, distance to the road's left
edge, heading error, the turn of the road ahead and the bearing of the lane 8 m and
20 m ahead. It learns them from lane lines, kerbs and the road's shape in the image.
On the real RC car there is no road map, so this is what the car will drive by.

Labels come from the road map while the teacher drives (``teacher_drive
--save-road-frames``), so no hand labelling is needed:

    python -m src.gta_sa.lane_detector train --frames <dir> --model models/lane_detector_v1.pt
    python -m src.gta_sa.lane_detector eval  --frames <dir> --model models/lane_detector_v1.pt

The test split holds out whole map squares, so every road there is new to the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Policy features the detector estimates, as normalised in the observation
# (schema.py): each is the map value / its norm, clipped to [-1, 1].
LANE_TARGETS = ("lane_err", "road_left", "road_dir_err", "turn_ahead", "aim_8m", "aim_20m")
# Physical scale of each target, for error reports in metres / degrees.
TARGET_UNITS = {"lane_err": (1.8, "m"), "road_left": (1.0, "norm"), "road_dir_err": (30.0, "deg"),
                "turn_ahead": (90.0, "deg"), "aim_8m": (90.0, "deg"), "aim_20m": (90.0, "deg")}
LOCATION_CELL_M = 120.0
DEFAULT_MODEL = "models/lane_detector_v1.pt"


class LaneNet(nn.Module):
    """Small CNN that keeps the layout: where a line sits in the image is the answer,
    so the last feature map is flattened instead of pooled away."""

    def __init__(self, height: int = 96, width: int = 160):
        super().__init__()

        def block(cin, cout, k=3):
            return nn.Sequential(nn.Conv2d(cin, cout, k, stride=2, padding=k // 2),
                                 nn.GroupNorm(8, cout), nn.ReLU(inplace=True))

        self.features = nn.Sequential(block(3, 24, 5), block(24, 32), block(32, 48), block(48, 64),
                                      nn.Conv2d(64, 32, 1), nn.ReLU(inplace=True))
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, height, width)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(n, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(128, len(LANE_TARGETS)), nn.Tanh())

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float in [0, 1]."""
    return torch.as_tensor(imgs).permute(0, 3, 1, 2).float().div_(255.0)


# Mean grey level of the top DARK_ROWS rows (the sky / street side) below which a frame
# counts as night: lane lines and kerbs vanish outside the headlight patch (2026-12-10:
# 28% of the first dash-camera frames). --min-brightness drops them.
DARK_ROWS = 40


def load_frames(frames, every: int = 1, min_brightness: float = 0.0) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Rows of labels.csv, images (N, H, W, 3) uint8 and targets (N, len(LANE_TARGETS)).

    ``frames``: one directory or several; ``dir@N`` keeps every Nth frame of that
    directory, otherwise ``every`` (consecutive frames are near-duplicates; memory).
    Each row's ``path`` is the image's full path.
    """
    from PIL import Image
    rows = []
    for spec in ([frames] if isinstance(frames, (str, Path)) else frames):
        spec = str(spec)
        d, n = (spec.rsplit("@", 1)[0], int(spec.rsplit("@", 1)[1])) if "@" in spec else (spec, every)
        d = Path(d)
        got = [dict(r, path=str(d / r["file"])) for r in csv.DictReader(open(d / "labels.csv", encoding="utf-8"))
               if (d / r["file"]).exists()][::n]
        print(f"[lane] {d}: {len(got)} frames (every {n})", flush=True)
        rows += got
    imgs = np.empty((len(rows),) + np.asarray(Image.open(rows[0]["path"])).shape, np.uint8)
    for i, r in enumerate(rows):
        imgs[i] = np.asarray(Image.open(r["path"]).convert("RGB"))
    if min_brightness > 0.0:
        keep = imgs[:, :DARK_ROWS].mean(axis=(1, 2, 3)) >= min_brightness
        print(f"[lane] dropped {int((~keep).sum())} dark frames (brightness < {min_brightness:g})", flush=True)
        rows = [r for r, k in zip(rows, keep) if k]
        imgs = imgs[keep]
    y = np.array([[float(r[k]) for k in LANE_TARGETS] for r in rows], dtype=np.float32)
    return rows, imgs, np.clip(y, -1.0, 1.0)


def split_by_location(rows: list[dict], test_fraction: float = 0.2, val_fraction: float = 0.1,
                      cell_m: float = LOCATION_CELL_M, seed: int = 0):
    """Indices of train / validation / test; whole map squares go to val and test."""
    cells = [(int(float(r["x"]) // cell_m), int(float(r["y"]) // cell_m)) for r in rows]
    per_cell: dict = {}
    for i, c in enumerate(cells):
        per_cell.setdefault(c, []).append(i)
    order = [list(per_cell)[i] for i in np.random.default_rng(seed).permutation(len(per_cell))]
    test, val, train = [], [], []
    for c in order:
        if len(test) < test_fraction * len(rows):
            test += per_cell[c]
        elif len(val) < val_fraction * len(rows):
            val += per_cell[c]
        else:
            train += per_cell[c]
    return np.array(train), np.array(val), np.array(test)


# Bins of the normalised lane offset for balanced sampling (--balance): most frames are
# near the lane centre, so unbalanced training learned "about centred" for every frame
# and could not see that the car was 4-10 m out of its lane (v11 round 7, 2026-12-08).
BALANCE_BINS = (-1.01, -0.95, -0.5, -0.2, 0.2, 0.5, 0.95, 1.01)


def balanced_weights(y: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Per-frame sampling weight: every lane-offset bin gets the same total weight (power 1)."""
    b = np.digitize(y[:, LANE_TARGETS.index("lane_err")], BALANCE_BINS)
    counts = np.bincount(b, minlength=len(BALANCE_BINS) + 1).astype(np.float64)
    w = 1.0 / np.maximum(counts[b], 1.0) ** power
    return w / w.sum()


def jitter(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Brightness / contrast / colour jitter per image (time of day, weather)."""
    n = x.shape[0]
    gain = torch.as_tensor(rng.uniform(0.7, 1.3, (n, 1, 1, 1)), dtype=x.dtype)
    tint = torch.as_tensor(rng.uniform(0.9, 1.1, (n, 3, 1, 1)), dtype=x.dtype)
    bias = torch.as_tensor(rng.uniform(-0.08, 0.08, (n, 1, 1, 1)), dtype=x.dtype)
    x = (x * gain * tint + bias).clamp_(0.0, 1.0)
    # small vertical shift (camera pitch / suspension bounce): the lane values stay
    shift = int(rng.integers(-4, 5))
    if shift:
        x = torch.roll(x, shifts=shift, dims=2)
    return x


def evaluate(model: LaneNet, imgs: np.ndarray, y: np.ndarray, batch: int = 256) -> dict:
    """Mean absolute error per target, normalised and in physical units."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            preds.append(model(to_tensor(imgs[i:i + batch])).numpy())
    p = np.concatenate(preds) if preds else np.zeros_like(y)
    out = {}
    for j, k in enumerate(LANE_TARGETS):
        scale, unit = TARGET_UNITS[k]
        mae = float(np.mean(np.abs(p[:, j] - y[:, j])))
        # correlation: does the estimate follow the truth at all
        corr = float(np.corrcoef(p[:, j], y[:, j])[0, 1]) if np.std(y[:, j]) > 1e-6 else float("nan")
        out[k] = {"mae_norm": round(mae, 4), f"mae_{unit}": round(mae * scale, 3), "corr": round(corr, 3)}
    out["mean_mae_norm"] = round(float(np.mean(np.abs(p - y))), 4)
    # frames well out of the lane (> 0.5 norm = 0.9 m): does the estimate get the side right
    j = LANE_TARGETS.index("lane_err")
    off = np.abs(y[:, j]) > 0.5
    if off.any():
        out["off_lane"] = {"frames": int(off.sum()),
                           "side_right": round(float(np.mean(np.sign(p[off, j]) == np.sign(y[off, j]))), 3),
                           "mae_m": round(float(np.mean(np.abs(p[off, j] - y[off, j]))) * TARGET_UNITS["lane_err"][0], 3)}
    return out


def train(frames, model_path: Path, epochs: int = 20, batch: int = 64, lr: float = 1e-3, seed: int = 0,
          every: int = 1, balance: float = 0.0, min_brightness: float = 0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows, imgs, y = load_frames(frames, every, min_brightness)
    tr, va, te = split_by_location(rows, seed=seed)
    h, w = imgs.shape[1:3]
    print(f"[lane] frames: train {len(tr)}, val {len(va)}, test {len(te)} ({h}x{w})")
    model = LaneNet(h, w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        if balance > 0:   # same number of steps, frames drawn evenly across lane-offset bins
            order = rng.choice(tr, size=len(tr), replace=True, p=balanced_weights(y[tr], balance))
        else:
            order = tr[rng.permutation(len(tr))]
        for i in range(0, len(order), batch):
            idx = np.sort(order[i:i + batch])
            x = jitter(to_tensor(imgs[idx]), rng)
            loss = nn.functional.smooth_l1_loss(model(x), torch.as_tensor(y[idx]), beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        sched.step()
        v = evaluate(model, imgs[va], y[va])
        print(f"[lane] epoch {ep:2d}: loss {np.mean(losses):.4f}  val mean MAE {v['mean_mae_norm']:.4f}  "
              f"lane {v['lane_err']['mae_m']:.2f} m  heading {v['road_dir_err']['mae_deg']:.1f} deg  "
              f"turn {v['turn_ahead']['mae_deg']:.1f} deg  off-lane side {v.get('off_lane', {}).get('side_right', float('nan')):.2f}"
              f"  ({time.time() - t0:.0f} s)", flush=True)
        if v["mean_mae_norm"] < best:
            best, best_state = v["mean_mae_norm"], {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "height": h, "width": w, "targets": LANE_TARGETS}, model_path)
    report = {"model": str(model_path), "train_frames": int(len(tr)),
              "val": evaluate(model, imgs[va], y[va]), "test_unseen_roads": evaluate(model, imgs[te], y[te])}
    model_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_unseen_roads"], indent=1))
    return report


class LaneDetector:
    """Runtime wrapper: ``detector(img) -> np.ndarray`` of LANE_TARGETS (normalised)."""

    def __init__(self, path: str = DEFAULT_MODEL):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model = LaneNet(ckpt["height"], ckpt["width"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model(to_tensor(img[None]))[0].numpy().astype(np.float32)


def add_lane_features(data: dict, frames: Path, detector: "LaneDetector", batch: int = 256) -> int:
    """Fill a recording's camera lane features from its saved road frames.

    Each step's ``road_frame`` (teacher_drive --save-road-frames) is run through the
    detector; steps without a frame keep the episode's last estimate (none yet:
    zeros), as the live env holds its last reading. Sets ``lane_pred`` and the cam_*
    block of ``obs`` (map_available = 1). Returns how many frames were read.
    """
    from PIL import Image
    from .schema import KINEMATIC_FEATURE_NAMES
    names = [str(n) for n in data["road_frame"]]
    have = [i for i, n in enumerate(names) if n and (frames / n).exists()]
    pred = np.full((len(names), len(LANE_TARGETS)), np.nan, np.float32)
    for k in range(0, len(have), batch):
        idx = have[k:k + batch]
        imgs = np.stack([np.asarray(Image.open(frames / names[i]).convert("RGB")) for i in idx])
        with torch.no_grad():
            pred[idx] = detector.model(to_tensor(imgs)).numpy()
    held, last_ep = np.zeros(len(LANE_TARGETS), np.float32), None
    filled = np.zeros_like(pred)
    for i in range(len(names)):
        if data["episode_id"][i] != last_ep:
            held, last_ep = np.zeros(len(LANE_TARGETS), np.float32), data["episode_id"][i]
        if np.all(np.isfinite(pred[i])):
            held = pred[i]
        filled[i] = held
    c = KINEMATIC_FEATURE_NAMES.index("cam_lane_err")
    obs = np.array(data["obs"], dtype=np.float32, copy=True)
    obs[:, c:c + len(LANE_TARGETS)] = filled
    obs[:, KINEMATIC_FEATURE_NAMES.index("map_available")] = 1.0
    data["obs"], data["lane_pred"] = obs, pred
    return len(have)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "eval", "annotate"),
                        help="annotate: fill the cam_* features of recordings (--data) from their road frames")
    parser.add_argument("--data", nargs="*", default=[])
    parser.add_argument("--frames", nargs="+", required=True,
                        help="frame directories; dir@N keeps every Nth frame of that one")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--every", type=int, default=1, help="train on every Nth frame")
    parser.add_argument("--min-brightness", type=float, default=0.0,
                        help="drop frames whose top rows are darker than this (night; 0 = keep all)")
    parser.add_argument("--balance", type=float, default=0.0,
                        help="sample frames evenly across lane-offset bins (1 = fully even, 0 = off)")
    args = parser.parse_args()
    if args.command == "train":
        train(args.frames, Path(args.model), epochs=args.epochs, every=args.every, balance=args.balance,
              min_brightness=args.min_brightness)
    elif args.command == "annotate":
        import glob
        det = LaneDetector(args.model)
        for path in sorted({p for pattern in args.data for p in glob.glob(pattern)}):
            with np.load(path) as f:
                data = {k: f[k] for k in f.files}
            if "road_frame" not in data or not any(str(n) for n in data["road_frame"]):
                print(f"[skip] {path}: no road frames recorded (live drives already carry the estimates)")
                continue
            n = add_lane_features(data, Path(args.frames[0]), det)
            np.savez_compressed(path, **data)
            print(f"[lane] {path}: {n} of {len(data['obs'])} steps read from road frames")
    else:
        rows, imgs, y = load_frames(args.frames, args.every, args.min_brightness)
        _, _, te = split_by_location(rows)
        det = LaneDetector(args.model)
        print(json.dumps(evaluate(det.model, imgs[te], y[te]), indent=1))


if __name__ == "__main__":
    main()

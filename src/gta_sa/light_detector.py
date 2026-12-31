"""Traffic-light detector: colour camera frame -> (none / red / amber / green, distance).

Trained on frames saved by ``teacher_drive --save-frames`` (labels.csv). The labels
come from the game's own light phase for the light on the car's path, so no hand
labelling is needed; at run time only the image is used, which is what lets the
driving policy *see* the light instead of being told its colour.

    python -m src.gta_sa.light_detector train --frames data/light_frames
    python -m src.gta_sa.light_detector eval  --frames data/light_frames

Test split: every frame of the sessions listed in ``--test-sessions`` (by default
the freeroam drives from the held-out spawns, session names ending "_teacher"
that the collector logged after its training-spawn runs) - never trained on.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CLASSES = ("none", "red", "amber", "green")
# Rows of the camera frame the detector looks at. Full-screen frames (data/light_frames,
# light_frames_v2, models up to light_detector_v4*): lights above row ~140, our own
# car's red tail lights below ~170, so 168. The zoomed camera (2026-11-25,
# data/light_frames_v3) shows only the upper-centre of the screen: all 320 rows.
# Models store theirs ("crop_rows") and LightDetector uses that.
CROP_ROWS = 320
IN_CHANNELS = 6                 # R, G, B + masks of saturated red / amber / green pixels
DIST_NORM_M = 60.0
# Distance head (2026-12-10): neither the chase-camera v6 nor the dash-camera v7 CNN
# really measures distance (v6 read ~11 m near a light and ~16 m far; v7 ~15 m flat).
# Tried and dropped: 8 x L1 distance loss (no gain by epoch 6), the same plus
# coordinate channels (training collapsed to one class), and an MLP on lamp-pixel
# grid positions (worse than always answering the median). The labels point at the
# far side of the junction, lamps are a few pixels wide, and ~55% of red frames are
# the wait at the stop line ~11 m out. The policy learns when to brake from how the
# detector output evolves on approach, so it is retrained on dash-camera drives.
DIST_LOSS_WEIGHT = 2.0          # x smooth-L1, as v6 / v7 were trained
MAX_LIGHT_M = 45.0
LOCATION_CELL_M = 150.0
DEFAULT_MODEL = "models/light_detector.pt"


class LightNet(nn.Module):
    """Small CNN; global max pooling suits 'a small bright dot somewhere in view'.

    coords=True appends two channels holding each pixel's row and column (CoordConv).
    Global pooling throws away *where* a lamp is, yet height and position in the
    frame are the main distance cues: without them the dash-camera detector answered
    ~15 m at any distance (2026-12-10).
    """

    def __init__(self, coords: bool = False):
        super().__init__()
        self.coords = coords

        def block(cin, cout, k=3):
            return nn.Sequential(nn.Conv2d(cin, cout, k, stride=2, padding=k // 2),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        # Smaller than the first version, which memorised junctions (train loss 0.13,
        # unseen-junction accuracy ~55%).
        self.features = nn.Sequential(block(IN_CHANNELS + (2 if coords else 0), 16, 5), block(16, 24), block(24, 32),
                                      block(32, 48), block(48, 64))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.cls = nn.Linear(64, len(CLASSES))
        self.dist = nn.Linear(64, 1)

    def forward(self, x):
        if self.coords:
            n, _, h, w = x.shape
            ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(n, 1, h, w)
            xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(n, 1, h, w)
            x = torch.cat([x, ys, xs], dim=1)
        f = self.features(x)
        pooled = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], dim=1)
        h = self.head(pooled)
        return self.cls(h), torch.sigmoid(self.dist(h)).squeeze(1)


def _colour_masks(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (3, H, W) float masks of bright, saturated red / amber / green.

    Traffic-light lamps are the most saturated, brightest dots in the scene; giving
    the network these masks makes colour, not junction appearance, the easy cue.
    """
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(axis=2), x.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    lit = (sat > 0.55) & (mx > 0.6)
    red = lit & (r >= mx - 1e-6) & (g < 0.45 * r)
    amber = lit & (r >= mx - 1e-6) & (g >= 0.45 * r) & (g < 0.9 * r) & (b < 0.4 * r)
    green = lit & (g >= mx - 1e-6) & (r < 0.75 * g)
    return np.stack([red, amber, green]).astype(np.float32)


# A lit pixel has max > 0.6 * 255 and min < 0.45 * max <= 114.75: whole-number bounds that let
# every such pixel through (and some others).
LIT_MAX_FROM, LIT_MIN_TO = 153, 115


def colour_masks(rgb: np.ndarray, planes: np.ndarray | None = None) -> np.ndarray:
    """:func:`_colour_masks`, worked out only where a pixel can be lit at all.

    Same result for every colour (tests/test_gta_sa_detector_speed.py goes through all 16.7
    million), ~10x less work: this ran on every step of a drive and, on a laptop whose
    processor and graphics share one power budget, slowed the game itself (2026-12-22).
    ``planes``: the same picture as contiguous (3, H, W), if the caller has it.
    """
    r, g, b = np.ascontiguousarray(rgb.transpose(2, 0, 1)) if planes is None else planes
    brightest = np.maximum(np.maximum(r, g), b)
    darkest = np.minimum(np.minimum(r, g), b)
    at = np.flatnonzero((brightest >= LIT_MAX_FROM) & (darkest <= LIT_MIN_TO))
    out = np.zeros((3, r.size), np.float32)
    if at.size:
        out[:, at] = _colour_masks(np.stack([r.ravel()[at], g.ravel()[at], b.ravel()[at]], axis=1)[None])[:, 0]
    return out.reshape(3, *r.shape)


GRID_Y, GRID_X = 4, 8
GRID_FEATURES = 3 * GRID_Y * GRID_X


def grid_features(img: np.ndarray, crop_rows: int | None = None) -> np.ndarray:
    """log(1 + count) of saturated red / amber / green pixels in each cell of a
    GRID_Y x GRID_X grid over the cropped frame (96 numbers).

    Where a colour appears matters as much as which: our light hangs above our
    lane, cross-street lights sit to the sides, and how high it is gives distance.
    On unseen junctions this beat both CNNs by a wide margin (80% vs 48-57%,
    2026-11-24): too few parameters to memorise what junctions look like.
    """
    m = colour_masks(img[:crop_rows or CROP_ROWS])
    h, w = m.shape[1] // GRID_Y * GRID_Y, m.shape[2] // GRID_X * GRID_X
    cells = m[:, :h, :w].reshape(3, GRID_Y, h // GRID_Y, GRID_X, w // GRID_X).sum(axis=(2, 4))
    return np.log1p(cells.ravel()).astype(np.float32)


class GridLightNet(nn.Module):
    """Small MLP on :func:`grid_features`: class logits and distance (0-1 of DIST_NORM_M)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(GRID_FEATURES, hidden), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(hidden, len(CLASSES))
        self.dist = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), torch.sigmoid(self.dist(h)).squeeze(1)


def train_grid(frames: Path, out: Path, steps: int = 600, seed: int = 0) -> dict:
    """Train :class:`GridLightNet` (location split); full-batch, seconds on a CPU."""
    from PIL import Image
    torch.manual_seed(seed)
    rows = load_rows(frames)
    tr, va, te = split_by_location(rows)
    print(f"[light] grid model; frames: train {len(tr)}, val {len(va)}, test {len(te)} (whole 150 m squares)",
          flush=True)

    def tensors(part):
        x = torch.tensor(np.array([grid_features(np.asarray(Image.open(frames / r["file"]).convert("RGB")))
                                   for r in part]))
        data = Frames(frames, part)
        return x, data.y, data.d

    xtr, ytr, dtr = tensors(tr)
    xva, yva, dva = tensors(va)
    weights = len(ytr) / (len(CLASSES) * torch.bincount(ytr, minlength=len(CLASSES)).float().clamp(min=1))
    model = GridLightNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss(weight=weights)
    best, best_state = -1.0, None
    for step in range(1, steps + 1):
        model.train()
        logits, dist = model(xtr)
        lit = ytr > 0
        loss = ce(logits, ytr) + 2.0 * nn.functional.smooth_l1_loss(dist[lit], dtr[lit])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0:
            m = evaluate_tensors(model, xva, yva, dva)
            recalls = [v for v in m["per_class_recall"].values() if v is not None]
            score = float(np.mean(recalls)) - 2.0 * (m["red_seen_as_green"] or 0.0)
            if score > best:
                best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"type": "grid", "state_dict": model.state_dict(), "classes": CLASSES, "crop_rows": CROP_ROWS,
                "grid": (GRID_Y, GRID_X), "dist_norm_m": DIST_NORM_M}, out)
    report = {"model": str(out), "type": "grid", "train_frames": len(tr),
              "val": evaluate_tensors(model, xva, yva, dva)}
    if te:
        xte, yte, dte = tensors(te)
        report["test_unseen_spawns"] = evaluate_tensors(model, xte, yte, dte)
        report["test_unseen_smoothed"] = smoothed_accuracy(model, xte, te)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def metrics(y: torch.Tensor, p: torch.Tensor, d: torch.Tensor, dp: torch.Tensor) -> dict:
    conf = np.zeros((4, 4), dtype=int)
    for t, q in zip(y.tolist(), p.tolist()):
        conf[t, q] += 1
    lit = y > 0
    red = conf[1].sum()
    stop_true = (y == 1) | (y == 2)
    stop_pred = (p == 1) | (p == 2)
    return {
        "frames": int(len(y)), "accuracy": float((p == y).float().mean()),
        "per_class_recall": {c: (float(conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
                             for i, c in enumerate(CLASSES)},
        "red_seen_as_green": float(conf[1, 3] / red) if red else None,
        "red_missed_as_none": float(conf[1, 0] / red) if red else None,
        # What driving needs: does it say "stop" (red / amber) when it should?
        "stop_recall": float((stop_pred & stop_true).sum() / max(1, stop_true.sum())),
        "go_frames_called_stop": float((stop_pred & ~stop_true).sum() / max(1, (~stop_true).sum())),
        "distance_mae_m": (dp[lit] - d[lit]).abs().mean().item() * DIST_NORM_M if lit.any() else float("nan"),
        "confusion_rows_true_cols_pred": {"labels": list(CLASSES), "matrix": conf.tolist()},
    }


def evaluate_tensors(model, x, y, d) -> dict:
    model.eval()
    with torch.no_grad():
        logits, dp = model(x)
    return metrics(y, logits.argmax(1), d, dp)


def smoothed_accuracy(model, x, rows, window: int = 5) -> dict:
    """Accuracy when each frame's class is the mean probability of the last ``window``
    frames of the same drive (frames ~0.2-0.3 s apart): the policy sees a stream."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x)[0], 1).numpy()
    y = np.array([CLASSES.index(r["phase"]) for r in rows])
    pred = np.empty(len(rows), dtype=int)
    for i, r in enumerate(rows):
        j = i
        while j > 0 and i - j + 1 < window and rows[j - 1]["session"] == r["session"] \
                and rows[j - 1]["episode"] == r["episode"] and int(r["step"]) - int(rows[j - 1]["step"]) <= 4 * window:
            j -= 1
        pred[i] = probs[j:i + 1].mean(0).argmax()
    return {"window": window, "accuracy": float((pred == y).mean()),
            "per_class_recall": {c: float((pred[y == k] == k).mean()) if (y == k).any() else None
                                 for k, c in enumerate(CLASSES)}}


def preprocess(img: np.ndarray) -> torch.Tensor:
    """uint8 (320, 320, 3) RGB -> float tensor (IN_CHANNELS, CROP_ROWS, 320)."""
    crop = img[:CROP_ROWS]
    planes = np.ascontiguousarray(crop.transpose(2, 0, 1))
    out = np.empty((IN_CHANNELS,) + planes.shape[1:], np.float32)
    np.divide(planes, np.float32(255.0), out=out[:3], dtype=np.float32)
    out[3:] = colour_masks(crop, planes)
    return torch.from_numpy(out)


def compiled(model: nn.Module, *example: torch.Tensor) -> nn.Module:
    """The same network prepared for repeated single pictures on the processor (layers merged,
    memory planned once). Falls back to the plain model if this torch cannot do it."""
    try:
        with torch.no_grad():
            fast = torch.jit.optimize_for_inference(torch.jit.freeze(torch.jit.trace(model.eval(), example)))
            for _ in range(3):              # the first runs still compile
                fast(*example)
        return fast
    except Exception as error:              # noqa: BLE001 - speed only, never a reason to stop
        print(f"[!] detector runs uncompiled: {error}")
        return model


def load_rows(frames: Path) -> list[dict]:
    rows = list(csv.DictReader(open(frames / "labels.csv", encoding="utf-8")))
    # "offpath": traffic lights nearby but none on our path (cross streets, past the
    # stop line, the next junction off our road). Their red is not ours: class none.
    # Without them the detector read every visible red as ours and the policy
    # stopped where it should not (2026-11-24).
    for r in rows:
        if r["phase"] == "offpath":
            r["phase"], r["offpath"] = "none", True
    # Lit frames only up to MAX_LIGHT_M: further out the light is a pixel or two and
    # the label is mostly guesswork.
    return [r for r in rows if r["phase"] in CLASSES and (frames / r["file"]).exists()
            and (r["phase"] == "none" or float(r["light_ahead_m"]) <= MAX_LIGHT_M)]


def split(rows: list[dict], test_sessions: set[str], val_fraction: float = 0.1, seed: int = 0,
          test_episodes: frozenset = frozenset()):
    """Test = whole sessions (and single (session, episode) drives) held out;
    validation = whole episodes of the rest."""
    held = lambda r: r["session"] in test_sessions or (r["session"], r["episode"]) in test_episodes
    test = [r for r in rows if held(r)]
    rest = [r for r in rows if not held(r)]
    episodes = sorted({(r["session"], r["episode"]) for r in rest})
    rng = np.random.default_rng(seed)
    val_eps = set(map(tuple, rng.permutation(np.array(episodes, dtype=object))[: max(1, int(len(episodes) * val_fraction))]))
    val = [r for r in rest if (r["session"], r["episode"]) in val_eps]
    train = [r for r in rest if (r["session"], r["episode"]) not in val_eps]
    return train, val, test


def split_by_location(rows: list[dict], test_fraction: float = 0.2, val_fraction: float = 0.1,
                      cell_m: float = LOCATION_CELL_M, seed: int = 0):
    """Whole map squares go to test / validation, so every junction seen there is new.

    Squares are drawn in random order until each split holds about its fraction of
    the LIT frames (the ones that matter); their no-light frames go along.
    """
    cell = lambda r: (int(float(r["x"]) // cell_m), int(float(r["y"]) // cell_m))
    lit_per_cell: dict = {}
    for r in rows:
        if r["phase"] != "none":
            lit_per_cell[cell(r)] = lit_per_cell.get(cell(r), 0) + 1
    cells = sorted({cell(r) for r in rows})
    rng = np.random.default_rng(seed)
    order = [cells[i] for i in rng.permutation(len(cells))]
    total_lit = max(1, sum(lit_per_cell.values()))
    test_cells, val_cells, lit_test, lit_val = set(), set(), 0, 0
    for c in order:
        n = lit_per_cell.get(c, 0)
        if lit_test < test_fraction * total_lit:
            test_cells.add(c); lit_test += n
        elif lit_val < val_fraction * total_lit:
            val_cells.add(c); lit_val += n
    train = [r for r in rows if cell(r) not in test_cells | val_cells]
    val = [r for r in rows if cell(r) in val_cells]
    test = [r for r in rows if cell(r) in test_cells]
    return train, val, test


class Frames:
    """Frames decoded from disk per batch: the machine has ~8 GB of RAM shared with
    the game, so the ~4 GB of crops cannot be held in memory."""

    def __init__(self, frames: Path, rows: list[dict]):
        self.frames, self.rows = frames, rows
        self.y = torch.tensor([CLASSES.index(r["phase"]) for r in rows], dtype=torch.long)
        self.d = torch.tensor([min(1.0, float(r["light_ahead_m"]) / DIST_NORM_M) if r["phase"] != "none" else 0.0
                               for r in rows], dtype=torch.float32)

    def __len__(self):
        return len(self.rows)

    def images(self, idx) -> torch.Tensor:
        from PIL import Image
        x = torch.empty((len(idx), IN_CHANNELS, CROP_ROWS, 320), dtype=torch.float32)
        for k, i in enumerate(idx):
            img = np.asarray(Image.open(self.frames / self.rows[int(i)]["file"]).convert("RGB"))
            x[k] = preprocess(img)
        return x


def augment(x: torch.Tensor) -> torch.Tensor:
    """Brightness / contrast jitter and a small shift. No mirroring: it would swap
    which side of the road 'our' light stands on."""
    n = x.shape[0]
    gain = torch.empty(n, 1, 1, 1).uniform_(0.7, 1.3)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.08, 0.08)
    x = x.clone()
    x[:, :3] = (x[:, :3] * gain + bias).clamp(0, 1)          # jitter the image, not the masks
    dy, dx = np.random.randint(-8, 9), np.random.randint(-12, 13)
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3))


def evaluate(model, data: "Frames", batch=128) -> dict:
    model.eval()
    preds, dists = [], []
    with torch.no_grad():
        for idx in torch.arange(len(data)).split(batch):
            logits, dist = model(data.images(idx))
            preds.append(logits.argmax(1)); dists.append(dist)
    p, dp = torch.cat(preds), torch.cat(dists)
    y, d = data.y, data.d
    conf = np.zeros((4, 4), dtype=int)
    for t, q in zip(y.tolist(), p.tolist()):
        conf[t, q] += 1
    lit = y > 0
    dist_err = (dp[lit] - d[lit]).abs().mean().item() * DIST_NORM_M if lit.any() else float("nan")
    red = conf[1].sum()
    return {
        "frames": int(len(y)), "accuracy": float((p == y).float().mean()),
        "per_class_recall": {c: (float(conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
                             for i, c in enumerate(CLASSES)},
        "red_seen_as_green": float(conf[1, 3] / red) if red else None,
        "red_missed_as_none": float(conf[1, 0] / red) if red else None,
        "distance_mae_m": dist_err,
        "confusion_rows_true_cols_pred": {"labels": list(CLASSES), "matrix": conf.tolist()},
    }


def train(frames: Path, out: Path, test_sessions: set[str], epochs: int = 12, batch: int = 64,
          lr: float = 2e-3, limit: int = 0, test_episodes: frozenset = frozenset()) -> dict:
    torch.manual_seed(0)
    rows = load_rows(frames)
    if limit:
        rows = rows[:limit]
    if test_sessions == {"by-location"}:
        tr, va, te = split_by_location(rows)
    else:
        tr, va, te = split(rows, test_sessions, test_episodes=test_episodes)
    if not tr:
        raise ValueError("no training frames left after the test/validation split")
    print(f"[light] frames: train {len(tr)}, val {len(va)}, test {len(te)} "
          f"(test sessions: {sorted(test_sessions)})", flush=True)
    dtrain, dval = Frames(frames, tr), Frames(frames, va)
    ytr, dtr = dtrain.y, dtrain.d
    counts = torch.bincount(ytr, minlength=4).float()
    weights = (counts.sum() / (4 * counts.clamp(min=1))).sqrt()
    print(f"[light] train class counts {dict(zip(CLASSES, counts.int().tolist()))}", flush=True)
    model = LightNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(ytr) / batch))
    ce = nn.CrossEntropyLoss(weight=weights)
    best, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for idx in torch.randperm(len(ytr)).split(batch):
            xb = augment(dtrain.images(idx))
            logits, dist = model(xb)
            lit = ytr[idx] > 0
            loss = ce(logits, ytr[idx])
            if lit.any():
                loss = loss + DIST_LOSS_WEIGHT * nn.functional.smooth_l1_loss(dist[lit], dtr[idx][lit])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += float(loss) * len(idx)
        m = evaluate(model, dval)
        # Selection: mean recall over the classes present (accuracy rewarded calling
        # everything red), minus twice the red-read-as-green rate.
        recalls = [v for v in m["per_class_recall"].values() if v is not None]
        score = float(np.mean(recalls)) - 2.0 * (m["red_seen_as_green"] or 0.0)
        print(f"[light] epoch {ep:2d}: loss {total / len(ytr):.3f}  val acc {m['accuracy']:.1%}  "
              f"mean recall {np.mean([v for v in m['per_class_recall'].values() if v is not None]):.1%}  "
              f"red->green {m['red_seen_as_green'] or 0:.1%}  dist MAE {m['distance_mae_m']:.1f} m  "
              f"({time.time() - t0:.0f} s)", flush=True)
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "crop_rows": CROP_ROWS,
                "dist_norm_m": DIST_NORM_M, "coords": model.coords}, out)
    report = {"model": str(out), "train_frames": len(tr), "val": evaluate(model, dval)}
    if te:
        report["test_unseen_spawns"] = evaluate(model, Frames(frames, te))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class LightDetector:
    """Run-time wrapper: image -> (class probabilities over CLASSES, distance m)."""

    def __init__(self, path: str = DEFAULT_MODEL):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.kind = ckpt.get("type", "cnn")
        self.crop_rows = int(ckpt.get("crop_rows", 168))
        self.model = GridLightNet() if self.kind == "grid" else LightNet(coords=bool(ckpt.get("coords", False)))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._run = self.model if self.kind == "grid" else compiled(
            self.model, torch.zeros(1, IN_CHANNELS, CROP_ROWS, 320))

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        x = torch.from_numpy(grid_features(img, self.crop_rows))[None] if self.kind == "grid" else preprocess(img)[None]
        logits, dist = (self._run if x.shape[-2:] == (CROP_ROWS, 320) else self.model)(x)
        return torch.softmax(logits, 1)[0].numpy(), float(dist[0]) * DIST_NORM_M


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "eval"))
    parser.add_argument("--frames", default="data/light_frames")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--test-sessions", nargs="*", default=None,
                        help="sessions held out for testing (default: the last session in labels.csv)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--model-type", choices=("grid", "cnn"), default="grid",
                        help="grid: colour counts per image region + small MLP (default); cnn: image CNN")
    parser.add_argument("--split", choices=("session", "location"), default="session",
                        help="location: whole 150 m map squares held out (needs x, y in labels.csv)")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N frames (smoke test)")
    parser.add_argument("--test-episodes", nargs="*", default=(), metavar="SESSION:EPISODE",
                        help="single drives held out for testing as well")
    args = parser.parse_args()
    frames = Path(args.frames)
    rows = load_rows(frames)
    if args.split == "location":
        test = {"by-location"}
    else:
        test = set(args.test_sessions) if args.test_sessions else {rows[-1]["session"]}
    if args.command == "train" and args.model_type == "grid":
        report = train_grid(frames, Path(args.model))
    elif args.command == "train":
        test_eps = frozenset(tuple(e.rsplit(":", 1)) for e in args.test_episodes)
        report = train(frames, Path(args.model), test, epochs=args.epochs, limit=args.limit,
                       test_episodes=test_eps)
    else:
        det = LightDetector(args.model)
        test_eps = frozenset(tuple(e.rsplit(":", 1)) for e in args.test_episodes)
        te = [r for r in rows if r["session"] in test or (r["session"], r["episode"]) in test_eps]
        report = evaluate(det.model, Frames(frames, te))
    print(json.dumps({k: v for k, v in report.items() if k != "confusion_rows_true_cols_pred"}, indent=2))


if __name__ == "__main__":
    main()

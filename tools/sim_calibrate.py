"""Build models/sim_calibration.npz: what the real camera detectors output in the game, by
situation, for src/gta_sa/sim_env.py (2026-12-18).

Light / junction detectors: every recorded step's detector output (P(none, red, amber,
green), distance estimate) is filed under the true situation - the light on our path (its
phase and a distance bin) or "none" - with the distance stored as the error against the true
distance. Lane detector: the map's true lane features are rebuilt from the recorded pose
(RoadObserver, the env's own code), a gain / bias per feature is fitted, and the leftover
errors are filed under "straight" / "turn". Rows stay in recording order: the simulator
reads consecutive rows while the situation lasts, so the errors keep their timing.

    python tools/sim_calibrate.py [--data "data/v15/v15_3*.npz" ...] [--out models/sim_calibration.npz]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gta_sa.env import RoadObserver  # noqa: E402
from src.gta_sa.perception import PerceptionFrame, VehiclePosition  # noqa: E402
from src.gta_sa.road_graph import NaviMap  # noqa: E402
from src.gta_sa.schema import KINEMATIC_FEATURE_NAMES, MAP_LANE_FEATURE_NAMES  # noqa: E402
from src.gta_sa.sim_env import LANE_TURN_SPLIT_DEG, LIGHT_DIST_EDGES, PHASE_TO_CLASS, light_bin  # noqa: E402

DEFAULT_DATA = ["data/v15/v15_3[0-8]_*.npz", "reports/review/v15_round_1[0-4]_*/drive.npz"]
LANE_BINS = 16
TRUTH_IDX = [KINEMATIC_FEATURE_NAMES.index(k) for k in MAP_LANE_FEATURE_NAMES]


def lane_truth(d, road_map: NaviMap) -> np.ndarray:
    """The map's lane features (MAP_LANE_FEATURE_NAMES) at every recorded step."""
    obs = RoadObserver(road_map)
    ep, pos, fw = d["episode_id"], d["position"].astype(float), d["forward"].astype(float)
    ts, sp = d["timestamp_ms"].astype(float), d["speed"].astype(float)
    out = np.full((len(ep), len(TRUTH_IDX)), np.nan, np.float32)
    last = None
    for i in range(len(ep)):
        if ep[i] != last:
            obs.reset()
            last = ep[i]
        if not np.all(np.isfinite(pos[i])) or not np.all(np.isfinite(fw[i])):
            continue
        frame = PerceptionFrame(sequence=i, tick=i, camera="replay", forward=(float(fw[i][0]), float(fw[i][1])),
                                position=VehiclePosition(float(pos[i][0]), float(pos[i][1]), 0.0),
                                timestamp_ms=float(ts[i]), speed=float(sp[i]))
        o, mapped = obs.observe(frame)
        if mapped.road is not None:
            out[i] = o[TRUTH_IDX]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=DEFAULT_DATA)
    ap.add_argument("--paths-dir", default="D:/games/GTA San Andreas/data/Paths")
    ap.add_argument("--out", default="models/sim_calibration.npz")
    a = ap.parse_args()
    files = sorted({f for pattern in a.data for f in glob.glob(pattern)})
    if not files:
        raise SystemExit("no recordings found")
    road_map = NaviMap.load(a.paths_dir)
    light: dict[str, list] = {}
    lane_pred, lane_true, lane_turn, lane_ep = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        need = ("light_probs", "light_est_m", "light_group", "light_phase", "light_ahead_m", "lane_pred")
        if not all(k in d.files for k in need):
            print(f"[skip] {f}: no detector outputs")
            continue
        probs, est = d["light_probs"].astype(np.float32), d["light_est_m"].astype(np.float32)
        group, phase, ahead = d["light_group"], d["light_phase"], d["light_ahead_m"].astype(np.float32)
        for i in range(len(probs)):
            cls, dist = 0, float("nan")
            if group[i] in (1, 2) and phase[i] in PHASE_TO_CLASS and 0.0 < ahead[i] <= LIGHT_DIST_EDGES[-1]:
                cls, dist = PHASE_TO_CLASS[int(phase[i])], float(ahead[i])
            e = float(est[i])
            light.setdefault(light_bin(cls, dist), []).append((*probs[i], e - dist if cls else e))
        truth = lane_truth(d, road_map)
        lane_pred.append(d["lane_pred"].astype(np.float32))
        lane_true.append(truth)
        lane_turn.append(np.abs(d["turn_ahead_deg"].astype(np.float32)))
        lane_ep.append(d["episode_id"].astype(np.int64) + 100000 * len(lane_ep))
        print(f"[+] {f}: {len(probs)} steps, lane detector output on "
              f"{np.isfinite(d['lane_pred'][:, 0]).mean():.0%}", flush=True)
    pred, true, turn = np.concatenate(lane_pred), np.concatenate(lane_true), np.concatenate(lane_turn)
    eps = np.concatenate(lane_ep)
    ok = np.isfinite(pred).all(axis=1) & np.isfinite(true).all(axis=1)
    gain, bias = np.ones(pred.shape[1], np.float32), np.zeros(pred.shape[1], np.float32)
    for j, name in enumerate(MAP_LANE_FEATURE_NAMES):
        x, y = true[ok, j].astype(np.float64), pred[ok, j].astype(np.float64)
        g = float(np.cov(x, y)[0, 1] / np.var(x)) if np.var(x) > 1e-9 else 0.0
        b = float(y.mean() - g * x.mean())
        gain[j], bias[j] = g, b
        r = y - (g * x + b)
        corr = float(np.corrcoef(x, y)[0, 1]) if np.var(x) > 1e-9 and np.var(y) > 1e-9 else float("nan")
        print(f"    lane {name:13s}: pred = {g:.2f} x true {b:+.3f}, error std {r.std():.3f}, corr {corr:.2f}, "
              f"true std {x.std():.3f}, pred std {y.std():.3f}")
    res = pred - (gain * np.nan_to_num(true) + bias)
    res[~np.isfinite(pred).all(axis=1)] = np.nan        # no detector output: stays "none"
    keep = np.isfinite(true).all(axis=1) | ~np.isfinite(pred).all(axis=1)
    # Conditional pools (2026-12-18): a linear fit over everything (gain ~0.18) badly
    # understated how well the detector follows the truth in normal driving (slope ~0.3,
    # r ~0.4 within 1.5 m of the lane centre): it is non-linear and saturates. Each output is
    # drawn from what the detector said when the true value was in the same quantile bin.
    cond = {}
    for j in range(pred.shape[1]):
        x, y = true[ok, j], pred[ok, j]
        edges = np.unique(np.quantile(x, np.linspace(0, 1, LANE_BINS + 1)))
        if len(edges) < 3:
            edges = np.array([x.min() - 1.0, x.max() + 1.0])
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        cond[f"lane_edges_{j}"] = edges.astype(np.float32)
        for k in range(len(edges) - 1):
            cond[f"lanecond__{j}_{k}"] = y[b == k].astype(np.float32)
        # Error model (2026-12-18): what the detector says for a true value (bin medians) plus
        # an error that is slow: lag-1 autocorrelation ~0.9, still 0.3-0.7 after 30 steps.
        # Resampled rows made it jumpy instead, and the game's best policy then left the road in
        # 21 of 30 simulated tests (2 of 30 in the game; 1 of 15 with a perfect lane camera).
        centre = np.array([np.median(x[b == k]) for k in range(len(edges) - 1)])
        med = np.array([np.median(y[b == k]) for k in range(len(edges) - 1)])
        std = np.array([y[b == k].std() for k in range(len(edges) - 1)])
        full_b = np.clip(np.searchsorted(edges, true[:, j], side="right") - 1, 0, len(edges) - 2)
        z = np.where(ok, (pred[:, j] - med[full_b]) / np.maximum(std[full_b], 1e-4), np.nan)
        lags = (1, 3, 10, 30)
        ac = []
        for lag in lags:
            same = (eps[lag:] == eps[:-lag]) & np.isfinite(z[lag:]) & np.isfinite(z[:-lag])
            ac.append(float(np.corrcoef(z[lag:][same], z[:-lag][same])[0, 1]))
        best = None
        for w in np.linspace(0.0, 1.0, 21):
            for f1 in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
                for f2 in (0.95, 0.97, 0.98, 0.985, 0.99, 0.995):
                    model = [w * f1 ** k + (1 - w) * f2 ** k for k in lags]
                    err = sum((m - a) ** 2 for m, a in zip(model, ac))
                    if best is None or err < best[0]:
                        best = (err, w, f1, f2)
        cond[f"lane_curve_{j}"] = np.stack([centre, med, std]).astype(np.float32)
        cond[f"lane_ar_{j}"] = np.array(best[1:], np.float32)
        # Per-drive model (what the simulator uses): within one drive the detector follows the
        # truth far better than the pooled numbers say (lane_err: median r 0.55-0.6, slope
        # ~0.33; its offset stays nearly constant through a drive). Pooled over all drives the
        # junction mismatches and per-drive offsets flatten it to slope ~0.05 and a policy
        # that drives 28/30 in the game left the road in the simulator.
        slopes, offsets, rstd, zs = [], [], [], []
        for e in np.unique(eps):
            m = (eps == e) & ok
            if m.sum() < 40:
                continue
            xe, ye = true[m, j], pred[m, j]
            if xe.std() > 0.03:
                a1, b1 = np.polyfit(xe, ye, 1)
                slopes.append(a1)
            else:
                a1 = np.nan
            # the offset on straight road only: at junctions the map "truth" is often a
            # different lane, which tripled the spread (0.17 vs 0.08-0.10 measured on the
            # policy's straight driving)
            st = turn[m] < LANE_TURN_SPLIT_DEG
            if st.sum() >= 20:
                offsets.append(float(np.median(ye[st] - (np.nanmedian(slopes) if slopes else 0.0) * xe[st])))
            r_e = ye - (a1 if np.isfinite(a1) else 0.0) * xe
            r_e = r_e - r_e.mean()
            rstd.append(r_e.std())
            zs.append(r_e / max(r_e.std(), 1e-4))
        lag_ac = []
        for lag in lags:
            num = [np.corrcoef(zz[lag:], zz[:-lag])[0, 1] for zz in zs if len(zz) > lag + 10]
            lag_ac.append(float(np.nanmedian(num)))
        best_e = None
        for w in np.linspace(0.0, 1.0, 21):
            for f1 in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9):
                for f2 in (0.9, 0.95, 0.97, 0.98, 0.99):
                    model = [w * f1 ** k + (1 - w) * f2 ** k for k in lags]
                    err = sum((m_ - a_) ** 2 for m_, a_ in zip(model, lag_ac))
                    if best_e is None or err < best_e[0]:
                        best_e = (err, w, f1, f2)
        slope = float(np.median(slopes)) if slopes else float(gain[j])
        cond[f"lane_drive_{j}"] = np.array([slope, float(np.mean(offsets)), float(np.std(offsets)),
                                            float(np.median(rstd)), *best_e[1:]], np.float32)
        print(f"    lane {MAP_LANE_FEATURE_NAMES[j]:13s}: per drive slope {slope:.2f} ({len(slopes)} drives), offset "
              f"{np.mean(offsets):+.3f} +- {np.std(offsets):.3f}, error std {np.median(rstd):.3f}, autocorr "
              + "/".join(f"{v:.2f}" for v in lag_ac) + f" -> {best_e[1]:.2f} AR({best_e[2]}) + AR({best_e[3]})")
        print(f"    lane {MAP_LANE_FEATURE_NAMES[j]:13s}: error autocorrelation lag 1/3/10/30 "
              + "/".join(f"{a:.2f}" for a in ac) + f" -> {best[1]:.2f} x AR({best[2]}) + {1 - best[1]:.2f} x AR({best[3]})")
    out = {"lane_gain": gain, "lane_bias": bias, **cond,
           "lane__straight": res[keep & (turn <= LANE_TURN_SPLIT_DEG)].astype(np.float32),
           "lane__turn": res[keep & (turn > LANE_TURN_SPLIT_DEG)].astype(np.float32),
           "sources": np.array(files)}
    for key, rows in sorted(light.items()):
        out["light__" + key] = np.array(rows, np.float32)
        arr = out["light__" + key]
        fin = np.isfinite(arr[:, 0])
        cls = np.argmax(arr[fin, :4], axis=1) if fin.any() else np.array([])
        print(f"    light {key:9s}: {len(arr):6d} rows, detector top class "
              + ", ".join(f"{n} {np.mean(cls == c):.0%}" for c, n in enumerate(("none", "red", "amber", "green")))
              + (f", distance error median {np.nanmedian(arr[:, 4]):+.1f} m" if key != "none" else ""))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[=] wrote {a.out}")


if __name__ == "__main__":
    main()

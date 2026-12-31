"""Per-episode training log: one JSON line per finished episode, plus a report.

``train_rl`` appends to ``<output>_episodes.jsonl`` (next to the model), so the
record of where and why episodes ended survives the terminal and the game log.

    python -m src.gta_sa.episode_log models/gta_sa_ppo_v3_episodes.jsonl
    python -m src.gta_sa.episode_log models/gta_sa_ppo_v3_episodes.jsonl --last 300
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable


class EpisodeLog:
    """Appends episode records; each line is flushed so a crash loses nothing."""

    def __init__(self, path: str | Path, session: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session = session or time.strftime("%Y%m%d_%H%M%S")
        self._file = open(self.path, "a", encoding="utf-8")
        self.count = 0

    def write(self, summary: dict[str, Any], timesteps: int) -> dict[str, Any]:
        self.count += 1
        record = {"session": self.session, "episode": self.count, "timesteps": int(timesteps),
                  "time": time.strftime("%Y-%m-%d %H:%M:%S"), **summary}
        self._file.write(json.dumps(record, default=_jsonable) + "\n")
        self._file.flush()
        return record

    def close(self) -> None:
        self._file.close()


def _jsonable(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def read(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue      # a line cut off by a crash
    return records


def _pct(n: int, total: int) -> str:
    return f"{100.0 * n / total:4.0f}%" if total else "   -"


def _median(values: Iterable[float]) -> float:
    v = sorted(x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x)))
    return v[len(v) // 2] if v else float("nan")


def report(records: list[dict[str, Any]], grid_m: float = 10.0, top: int = 8) -> str:
    """Where and why episodes end, per route."""
    if not records:
        return "no episodes"
    lines = [f"{len(records)} episodes, sessions: {', '.join(sorted({r.get('session', '?') for r in records}))}"]
    by_route = collections.defaultdict(list)
    for r in records:
        by_route[r.get("scenario_name") or "?"].append(r)
    for route, eps in sorted(by_route.items()):
        n = len(eps)
        reasons = collections.Counter(r.get("reason") or "other" for r in eps)
        lines.append("")
        lines.append(f"== {route}: {n} episodes, median route {_median(r.get('route_progress_m') for r in eps):.0f} m, "
                     f"median {_median(r.get('steps') for r in eps):.0f} steps")
        lines.append("   ends: " + ", ".join(f"{k} {_pct(v, n).strip()}" for k, v in reasons.most_common()))
        details = collections.Counter(f"{r.get('reason')}:{r.get('detail')}" for r in eps if r.get("detail"))
        if details:
            lines.append("   detail: " + ", ".join(f"{k} {v}" for k, v in details.most_common(6)))
        off = [r for r in eps if r.get("reason") == "offroad"]
        if off:
            offsets = [r.get("lane_offset_m") for r in off]
            surfaces = collections.Counter(s for r in off for s in (r.get("surfaces") or []))
            lines.append(f"   off-road: lane offset at end median {_median(offsets):+.1f} m "
                         f"(right lane centre -2.7, edges {_median(r.get('right_edge_m') for r in off):+.1f} / "
                         f"{_median(r.get('left_edge_m') for r in off):+.1f}), "
                         f"speed {_median(r.get('speed_mps') for r in off):.1f} m/s, "
                         f"turn ahead {_median(r.get('turn_ahead_deg') for r in off):+.0f} deg")
            if surfaces:
                lines.append("   wheel surfaces at off-road end: "
                             + ", ".join(f"{k} {v}" for k, v in surfaces.most_common(6)))
            drift = [_drift(r.get("trace")) for r in off]
            drift = [d for d in drift if d is not None]
            if drift:
                lines.append(f"   lane offset change over the last steps: median {_median(drift):+.2f} m "
                             "(negative = drifting right)")
        spots = collections.Counter()
        for r in eps:
            if r.get("reason") in ("offroad", "collision") and r.get("x") is not None:
                spots[(round(r["x"] / grid_m) * grid_m, round(r["y"] / grid_m) * grid_m, r["reason"])] += 1
        if spots:
            lines.append(f"   end hot spots ({grid_m:g} m grid): " + "; ".join(
                f"({x:.0f}, {y:.0f}) {why} x{c}" for (x, y, why), c in spots.most_common(top)))
    return "\n".join(lines)


def _drift(trace) -> float | None:
    if not trace:
        return None
    offsets = [t[2] for t in trace if len(t) > 2 and t[2] is not None]
    return offsets[-1] - offsets[0] if len(offsets) >= 2 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", help="<output>_episodes.jsonl written by train_rl")
    parser.add_argument("--last", type=int, default=0, help="only the last N episodes")
    parser.add_argument("--session", default=None, help="only one training session (its id)")
    args = parser.parse_args()
    records = read(args.log)
    if args.session:
        records = [r for r in records if r.get("session") == args.session]
    if args.last:
        records = records[-args.last:]
    print(report(records))


if __name__ == "__main__":
    main()

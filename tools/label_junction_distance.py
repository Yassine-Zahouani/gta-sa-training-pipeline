"""Label saved road frames with the distance to the next traffic light ahead (2026-12-13).

The dash-camera light detector sees lamps only a few pixels wide and cannot tell how
far away a light is; the road camera sees the stop line and crosswalk, which are big.
This writes <frames dir>/junction.csv (file, light_m) from the road map: light_m is the
distance along the road to the first light point ahead (NaviMap.light_ahead, the same
point the teacher's light rule uses), blank when no light is within MAX_M. Heading
comes from the nearest frames of the same episode where the car had moved (a car
waiting at a red keeps its arrival heading); frames of an episode that never moved
get no label.

usage: python tools/label_junction_distance.py DIR [DIR ...]
"""
import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gta_sa.road_graph import NaviMap  # noqa: E402

PATHS_DIR = os.environ.get("GTA_DIR", "D:/games/GTA San Andreas") + "/data/Paths"
MAX_M = 60.0
MIN_MOVE_M = 0.8          # neighbouring frames closer than this: heading unknown


def junction_ahead(road_map: NaviMap, position, x: float, y: float, max_m: float = MAX_M):
    """Metres along the road to the next node where 3+ links meet (any junction, lights or
    not): the walk of NaviMap.light_ahead. A crosswalk and an opening road look the same
    whether or not the junction has lights; the camera can learn this, the light
    detector then says whether there is a light to stop for."""
    import math as _m
    link, tx, ty = position.link, position.travel_x, position.travel_y
    cx, cy = link.x, link.y
    s = tx * (x - cx) + ty * (y - cy)
    if (link.bx - link.ax) * tx + (link.by - link.ay) * ty >= 0:
        exit_x, exit_y = link.bx, link.by
    else:
        exit_x, exit_y = link.ax, link.ay
    end = tx * (exit_x - cx) + ty * (exit_y - cy)
    travelled = 0.0
    for _ in range(32):
        travelled += end - s
        if travelled > max_m:
            return None
        if travelled > -2.0 and len(road_map._links_at(exit_x, exit_y)) >= 3:
            return max(0.0, travelled)
        best = road_map._next_link(link, exit_x, exit_y, tx, ty)
        if best is None:
            return None
        _, link, far_x, far_y, dx, dy, _ = best
        dnorm = _m.hypot(link.dir_x, link.dir_y) or 1.0
        tx, ty = link.dir_x / dnorm, link.dir_y / dnorm
        if tx * dx + ty * dy < 0:
            tx, ty = -tx, -ty
        cx, cy = link.x, link.y
        s = tx * (exit_x - cx) + ty * (exit_y - cy)
        end = tx * (far_x - cx) + ty * (far_y - cy)
        exit_x, exit_y = far_x, far_y
    return None


def heading(ep_rows: list, i: int):
    """Direction of travel at frame i: from the nearest earlier frame at least MIN_MOVE_M
    away (a car waiting at a red keeps the heading it arrived with), else the nearest
    later one. (None, None) when the car never moved."""
    x, y = float(ep_rows[i]["x"]), float(ep_rows[i]["y"])
    for j in range(i - 1, max(-1, i - 200), -1):
        dx, dy = x - float(ep_rows[j]["x"]), y - float(ep_rows[j]["y"])
        if math.hypot(dx, dy) >= MIN_MOVE_M:
            return dx, dy
    for j in range(i + 1, min(len(ep_rows), i + 200)):
        dx, dy = float(ep_rows[j]["x"]) - x, float(ep_rows[j]["y"]) - y
        if math.hypot(dx, dy) >= MIN_MOVE_M:
            return dx, dy
    return None, None


def label_dir(road_map: NaviMap, d: Path) -> tuple[int, int, int]:
    rows = list(csv.DictReader(open(d / "labels.csv", encoding="utf-8")))
    eps = defaultdict(list)
    for r in rows:
        eps[(r["session"], r["episode"])].append(r)
    out, n_light, n_none, n_skip = [], 0, 0, 0
    for ep_rows in eps.values():
        ep_rows.sort(key=lambda r: int(r["step"]))
        prev_link = None
        for i, r in enumerate(ep_rows):
            x, y = float(r["x"]), float(r["y"])
            fx, fy = heading(ep_rows, i)
            if fx is None:
                out.append((r["file"], "", "")); n_skip += 1
                continue
            pos = road_map.locate(x, y, fx, fy, prefer=prev_link)
            if pos is None:
                out.append((r["file"], "", "")); n_skip += 1
                continue
            prev_link = pos.link
            hit = road_map.light_ahead(pos, x, y, MAX_M)
            junc = junction_ahead(road_map, pos, x, y)
            jtxt = f"{junc:.2f}" if junc is not None else f"{MAX_M:.1f}"
            if hit is None:
                out.append((r["file"], f"{MAX_M:.1f}", jtxt)); n_none += 1
            else:
                out.append((r["file"], f"{max(0.0, hit[1]):.2f}", jtxt)); n_light += 1
    with open(d / "junction.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "light_m", "junction_m"])
        w.writerows(out)
    return n_light, n_none, n_skip


def main():
    road_map = NaviMap.load(Path(PATHS_DIR))
    for arg in sys.argv[1:]:
        d = Path(arg)
        n_light, n_none, n_skip = label_dir(road_map, d)
        print(f"{d}: light ahead {n_light}, none within {MAX_M:.0f} m {n_none}, unlabelled {n_skip}")


if __name__ == "__main__":
    main()

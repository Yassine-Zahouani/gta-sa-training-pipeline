"""List the start points that do not stand on a road, for data/bad_spawns.txt (teacher_drive skips them).

Reads the ground under every start point from the game's collision files (src/gta_sa/ground_map.py):
road under the car and 10 m ahead, and at least MIN_WIDTH_M of road across. The game need not run.
usage: python tools/check_spawn_ground.py [--game "D:/games/GTA San Andreas"] [--write]
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gta_sa.ground_map import GroundMap  # noqa: E402
from src.gta_sa.light_spawns import (BAD_SPAWNS_FILE, GAME_RIGHT_OFFSET_M, light_spawns, load_bad_spawns,  # noqa: E402
                                     road_spawns, without_bad)
from src.gta_sa.road_graph import NaviMap, RegionMap, RoadGraph  # noqa: E402
from src.gta_sa.surfaces import ROAD, classify_surface, load_surface_names  # noqa: E402

MIN_WIDTH_M = 8.0           # 95% of the streets are 9 m or wider
KERB_M = 0.12               # a step this high within half a metre ends the road
CITIES = {"ls": (0, -3000, 3000, -700), "other": (-3000, -3000, 3000, 3000)}


def fault(ground: GroundMap, names: list[str], spawn) -> str | None:
    """Why this start point is no road, or None."""
    def look(x, y, z):
        hit = ground.at(x, y, z)
        return (None, z) if hit is None else (names[hit[0]], hit[1])

    d = math.hypot(spawn.nx - spawn.x, spawn.ny - spawn.y) or 1.0
    fx, fy = (spawn.nx - spawn.x) / d, (spawn.ny - spawn.y) / d
    x, y = spawn.x + GAME_RIGHT_OFFSET_M * fy, spawn.y - GAME_RIGHT_OFFSET_M * fx     # where the game puts the car
    name, z0 = look(x, y, spawn.z)
    z = z0
    for ahead in (0.0, 5.0, 10.0):
        name, z = look(x + ahead * fx, y + ahead * fy, z)
        if name is None or classify_surface(name) != ROAD:
            return f"{name or 'no ground'} {ahead:.0f} m ahead"
    width = 0.0
    for side in (1, -1):
        z = z0
        for k in range(1, 25):
            name, new = look(x + side * k * 0.5 * fy, y - side * k * 0.5 * fx, z)
            if name is None or classify_surface(name) != ROAD or abs(new - z) > KERB_M:
                break
            z, width = new, width + 0.5
    return f"only {width:.1f} m wide" if width < MIN_WIDTH_M else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", default="D:/games/GTA San Andreas")
    ap.add_argument("--write", action="store_true", help=f"add them to {BAD_SPAWNS_FILE}")
    a = ap.parse_args()
    paths = Path(a.game) / "data" / "paths"
    road_map, graph, region = NaviMap.load(paths), RoadGraph.load(paths), RegionMap.load(paths.parent)
    names, known, new = load_surface_names(paths.parent), load_bad_spawns(), []
    for area, box in CITIES.items():
        ground = GroundMap.load(a.game, box)
        for kind, make in (("road", road_spawns), ("light", light_spawns)):
            spawns = without_bad(make(road_map, graph, region, area=area), known)
            bad = [(s, why) for s in spawns if (why := fault(ground, names, s))]
            print(f"{area} {kind}: {len(spawns)} start points, {len(bad)} not on a proper road")
            for s, why in bad:
                print(f"   {s.x:.0f} {s.y:.0f} {why}")
            new += bad
    if a.write and new:
        with open(BAD_SPAWNS_FILE, "a", encoding="utf-8") as f:
            f.writelines(f"{s.x:.1f} {s.y:.1f} {why}\n" for s, why in new)
        print(f"added {len(new)} to {BAD_SPAWNS_FILE}")


if __name__ == "__main__":
    main()

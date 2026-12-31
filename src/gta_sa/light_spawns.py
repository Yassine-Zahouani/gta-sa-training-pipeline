"""Spawn points on the approach to traffic-light junctions, for camera data collection.

The scripted routes pass only ~60 distinct lit junctions, too few for the light
detector to learn what a light looks like rather than what those junctions look
like (2026-11-25: ~86% on seen junctions, ~50% on unseen). GTA's road map marks
every light link, so every approach to a lit junction can be a spawn point.

A spawn is ``APPROACH_M`` back along the road from the light point, on a lane of
the travel direction, facing the junction. ``light_spawns`` checks each one with
the same ``NaviMap.light_ahead`` the teacher uses, so the teacher will see the light.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .road_graph import NaviMap, RoadGraph, RegionMap

APPROACH_M = 55.0          # spawn this far before the light point (the teacher looks 60 m ahead)
MIN_APPROACH_M = 35.0      # less straight road than this before the light: skip
STEP_BACK_MAX = 12


# The game places a spawn this far right of the spawn point (bridge/gtasa_control.js
# RIGHT_LANE_OFFSET_M): the right lane of a two-way road without a median.
GAME_RIGHT_OFFSET_M = 2.7
# Los Santos airport grounds: its taxiways and service roads are in the road map,
# and spawns there put the car on airfield tarmac / dirt (user report 2026-12-09:
# 95 of 870 road spawns). The public road along the north fence (y > -2210) stays.
AIRPORT_BOX = (1300.0, -2800.0, 2245.0, -2210.0)       # x0, y0, x1, y1


def in_airport(x: float, y: float) -> bool:
    x0, y0, x1, y1 = AIRPORT_BOX
    return x0 < x < x1 and y0 < y < y1


# The rest of the map (2026-12-21, user: "add new roads from the closed parts of the map").
# "ls" keeps the Los Santos spawns the held-out tests were scored on; "other" is the San
# Fierro and Las Venturas city boxes (map.zon islands 2, 3); "all" both. The countryside
# (outside every island box) is left out, user 2026-12-21: "remove country side and dirt
# roads spawn only asphalt roads that are lined up and has lanes" - see city_road_ok. The police stay off: the control script holds the max wanted level at 0 and
# clears it every tick, so entering a locked island gets no stars.
SPAWN_AREAS = ("ls", "other", "all")
# Airfields like the LS one (taxiways, tarmac): SF + LV airports and the Verdant Meadows
# airstrip (info.zon zone names), and Area 69 (restricted base: x 15-385, y 1720-2120).
# + rural zones that fall inside the LV and SF island boxes (desert, Red County, the quarry)
EXCLUDED_ZONE_PREFIXES = ("SFAIR", "VAIR", "MEAD", "BONE", "RED", "QUARY")
AREA69_BOX = (-20.0, 1680.0, 440.0, 2160.0)


# Outside Los Santos a road spawn must look like a city street (the road map has no
# surface field, so asphalt is judged by its shape): a lane each way, or 2+ lanes one way,
# and a straight road - STRAIGHT_COS (about 18 degrees) at every node for STRAIGHT_AHEAD_M
# ahead and STRAIGHT_BEHIND_M behind, never more than that off the spawn heading.
STRAIGHT_COS = 0.95
STRAIGHT_AHEAD_M = 40.0
STRAIGHT_BEHIND_M = 20.0


def _straight_run(road_map: NaviMap, link, x: float, y: float, hx: float, hy: float, metres: float) -> bool:
    """From link end (x, y) heading (hx, hy): does the road go on straight for ``metres``?"""
    h0x, h0y, gone = hx, hy, 0.0
    for _ in range(40):
        best = road_map._next_link(link, x, y, hx, hy)
        if best is None or best[0] < STRAIGHT_COS:
            return False
        _, link, x, y, hx, hy, length = best
        if hx * h0x + hy * h0y < STRAIGHT_COS:
            return False
        gone += length
        if gone >= metres:
            return True
    return False


def city_road_ok(road_map: NaviMap, link, tx: float, ty: float) -> bool:
    """Lanes and a straight run for a spawn on ``link`` driving (tx, ty) (unit vector)."""
    dn = math.hypot(link.dir_x, link.dir_y) or 1.0
    along_navi = (link.dir_x * tx + link.dir_y * ty) / dn >= 0
    ours, theirs = (link.right_lanes, link.left_lanes) if along_navi else (link.left_lanes, link.right_lanes)
    if not (ours >= 1 and theirs >= 1 or ours >= 2):
        return False
    lx, ly = link.bx - link.ax, link.by - link.ay
    ll = math.hypot(lx, ly) or 1.0
    if abs(lx * tx + ly * ty) / ll < STRAIGHT_COS:
        return False
    forward = lx * tx + ly * ty >= 0
    (ex, ey), (bx, by) = ((link.bx, link.by), (link.ax, link.ay)) if forward else ((link.ax, link.ay), (link.bx, link.by))
    return (_straight_run(road_map, link, ex, ey, tx, ty, STRAIGHT_AHEAD_M)
            and _straight_run(road_map, link, bx, by, -tx, -ty, STRAIGHT_BEHIND_M))


def is_street(link) -> bool:
    """A real street: open to the game's traffic, with a lane each way or 2+ lanes one way.

    User 2026-12-23: "some spawns include driveways and a beach path". Those are the ``closed``
    links and the single-lane ones. What stands on odd ground all the same is listed in
    BAD_SPAWNS_FILE by tools/check_spawn_ground.py.
    """
    return not link.closed and link.right_lanes + link.left_lanes >= 2


def in_area(region: RegionMap | None, x: float, y: float, area: str = "ls") -> bool:
    """Spawn allowed in this area and not on an airfield / restricted base."""
    if in_airport(x, y):
        return False
    if region is None:
        return True
    is_ls = region.is_los_santos(x, y)
    if area == "ls" and not is_ls or area == "other" and is_ls:
        return False
    if not is_ls:
        if region.island_of(x, y) is None:          # countryside: dirt tracks, rural roads
            return False
        x0, y0, x1, y1 = AREA69_BOX
        if x0 < x < x1 and y0 < y < y1:
            return False
        name = region.zone_name_of(x, y) or ""
        if name.upper().startswith(EXCLUDED_ZONE_PREFIXES):
            return False
    return True


# Spawns outside Los Santos are not checked in the game: GTA's road map does not say which
# roads are dirt (off-road for the env), so a spawn can still sit on dirt (a park path, a lot).
# teacher_drive adds a spawn that ends off-road within BAD_SPAWN_STEPS to this list, and
# spawns within BAD_SPAWN_RADIUS_M of a listed one are skipped from then on.
BAD_SPAWNS_FILE = "data/bad_spawns.txt"
BAD_SPAWN_STEPS = 12
BAD_SPAWN_RADIUS_M = 8.0


def load_bad_spawns(path: str = BAD_SPAWNS_FILE) -> list[tuple[float, float]]:
    try:
        lines = open(path, encoding="utf-8").read().split("\n")
    except OSError:
        return []
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            try:
                out.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    return out


def without_bad(spawns: list["LightSpawn"], bad: list[tuple[float, float]]) -> list["LightSpawn"]:
    if not bad:
        return spawns
    r2 = BAD_SPAWN_RADIUS_M ** 2
    return [s for s in spawns if all((s.x - bx) ** 2 + (s.y - by) ** 2 > r2 for bx, by in bad)]


def add_bad_spawn(spawn: "LightSpawn", note: str = "", path: str = BAD_SPAWNS_FILE) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{spawn.x:.1f} {spawn.y:.1f} {note}\n")


def right_lane_shift(road_map: NaviMap, x: float, y: float, fx: float, fy: float) -> float | None:
    """How much further right than GAME_RIGHT_OFFSET_M the rightmost lane of our way is.

    Wide roads (a median, three lanes a way) and one-way roads do not have their
    right lane 2.7 m right of the centre line: spawns there put the car on the
    median or among oncoming traffic (user report 2026-12-09). None = no lane our way.
    """
    lane = road_map.locate(x, y, fx, fy, max_metres=4.0)
    if lane is None or not lane.lane_centres:
        return None
    return -min(lane.lane_centres) - GAME_RIGHT_OFFSET_M


@dataclass(frozen=True)
class LightSpawn:
    x: float                 # a point on the road's centre line, APPROACH_M before the light
    y: float
    z: float
    nx: float                # the next centre-line point toward the junction (gives the heading)
    ny: float
    light_x: float
    light_y: float
    group: int


def is_heldout(spawn: LightSpawn) -> bool:
    """One junction in five (by its 40 m map cell) is kept for testing only."""
    ix, iy = round(spawn.light_x / 40.0), round(spawn.light_y / 40.0)
    return ((ix * 73856093) ^ (iy * 19349663)) % 5 == 0


def _walk_back(road_map: NaviMap, link, entry_x: float, entry_y: float, hx: float, hy: float,
               metres: float) -> list[tuple[float, float]]:
    """Centre-line points going back from ``entry`` (heading ``hx, hy`` = away from the junction)."""
    pts, gone = [(entry_x, entry_y)], 0.0
    for _ in range(STEP_BACK_MAX):
        best = road_map._next_link(link, entry_x, entry_y, hx, hy)
        if best is None or best[0] < 0.7:             # stop at sharp bends: want a straight approach
            break
        _, link, entry_x, entry_y, hx, hy, length = best
        gone += length
        pts.append((entry_x, entry_y))
        if gone >= metres:
            break
    return pts if gone >= MIN_APPROACH_M else []


def light_spawns(road_map: NaviMap, graph: RoadGraph, region: RegionMap | None = None,
                 area: str = "ls") -> list[LightSpawn]:
    spawns, seen = [], set()
    for link in road_map.links:
        if link.light_group not in (1, 2):
            continue
        dn = math.hypot(link.dir_x, link.dir_y) or 1.0
        for sign in (1.0, -1.0):
            tx, ty = sign * link.dir_x / dn, sign * link.dir_y / dn
            # lanes of this travel direction exist?
            along = (link.bx - link.ax) * tx + (link.by - link.ay) * ty >= 0
            exit_x, exit_y = (link.bx, link.by) if along else (link.ax, link.ay)
            entry_x, entry_y = (link.ax, link.ay) if along else (link.bx, link.by)
            lanes = link.right_lanes if sign > 0 else link.left_lanes
            if lanes == 0:
                continue
            if not road_map._junction_within(link, exit_x, exit_y, tx, ty, 13.0):
                continue
            pts = _walk_back(road_map, link, entry_x, entry_y, -tx, -ty, APPROACH_M)
            if len(pts) < 2:
                continue
            (sx, sy), (nx, ny) = pts[-1], pts[-2]
            if not in_area(region, sx, sy, area):
                continue
            key = (round(link.x), round(link.y), sign)
            if key in seen:
                continue
            node, dist = graph.nearest_node(sx, sy)
            if dist > 12.0:
                continue
            # The teacher must find this light from the spawn (right lane, facing the junction).
            fx, fy = nx - sx, ny - sy
            fl = math.hypot(fx, fy) or 1.0
            fx, fy = fx / fl, fy / fl
            px, py = sx + 2.7 * fy, sy - 2.7 * fx
            lane = road_map.locate(px, py, fx, fy)
            if lane is None or not is_street(lane.link):
                continue
            found = road_map.light_ahead(lane, px, py, 70.0)
            if found is None:
                continue
            shift = right_lane_shift(road_map, sx, sy, fx, fy)
            if shift is None:
                continue
            seen.add(key)
            spawns.append(LightSpawn(sx + shift * fy, sy - shift * fx, node.z, nx + shift * fy, ny - shift * fx,
                                     link.x, link.y, link.light_group))
    return spawns


# Path nodes at z ~ 0 are sea level (beach roads, piers, docks): 2 of them dropped the car
# into the sea in v15 DAgger drives (205, -1992 and 1099, -2851, 2026-12-17). All 15
# road spawns at z < 1 m are skipped; the lowest real road spawn is ~3.8 m.
MIN_SPAWN_Z_M = 1.0


def road_spawns(road_map: NaviMap, graph: RoadGraph, region: RegionMap | None = None,
                spacing_m: float = 60.0, area: str = "ls") -> list[LightSpawn]:
    """Spawn points on any road of ``area`` with a lane our way, about one per ``spacing_m``.

    For the lane detector: the light junctions alone show too few kinds of street
    (2026-12-07). Spawns sit on the centre line of a link's middle, facing its
    travel direction; ``light_x/y`` hold the spawn itself and ``group`` 0 (no light).
    """
    spawns, taken = [], set()
    for link in road_map.links:
        cell = (round(link.x / spacing_m), round(link.y / spacing_m))
        if cell in taken:
            continue
        if not in_area(region, link.x, link.y, area):
            continue
        dn = math.hypot(link.dir_x, link.dir_y) or 1.0
        for sign in (1.0, -1.0):
            lanes = link.right_lanes if sign > 0 else link.left_lanes
            if lanes == 0 or not is_street(link):
                continue
            tx, ty = sign * link.dir_x / dn, sign * link.dir_y / dn
            if region is not None and not region.is_los_santos(link.x, link.y) \
                    and not city_road_ok(road_map, link, tx, ty):
                continue
            node, dist = graph.nearest_node(link.x, link.y)
            if dist > 12.0:
                continue
            # The link's own height: the nearest node can lie on a freeway above or a street below
            # (17 Los Santos starts, 2026-12-23: one put the car on a freeway, facing its barrier).
            z = node.z if link.az is None else (link.az + link.bz) / 2.0
            if z < MIN_SPAWN_Z_M:          # sea level: the car is dropped into the water
                continue
            px, py = link.x + 2.7 * ty, link.y - 2.7 * tx      # right lane of that direction
            lane = road_map.locate(px, py, tx, ty)
            if lane is None or not is_street(lane.link):
                continue
            shift = right_lane_shift(road_map, link.x, link.y, tx, ty)
            if shift is None:
                continue
            sx, sy = link.x + shift * ty, link.y - shift * tx
            taken.add(cell)
            spawns.append(LightSpawn(sx, sy, z, sx + 5.0 * tx, sy + 5.0 * ty, link.x, link.y, 0))
            break
    return spawns

"""Offline GTA SA path-node graph: NODES*.DAT parsing, curvature, regions.

Evidence trail: ``reports/ghidra_training_findings.md``. The binary loads its
road graph from ``data\\paths\\nodes%d.dat`` (format string verified in
``gta_sa.exe`` at 0x859ab2), and this module parses those same files offline, so
features derived here match what the game drives on by construction. Nothing
here touches the game, the game install, or a running process.

File layout (verified against the shipped files; NODES0 sums to exactly its
13,458 bytes):

===================  ========  ===============================================
section              size      contents
===================  ========  ===============================================
header               20        5 x INT32: N, C, P, V, L (N = C + P)
path nodes           28 x N    C vehicle nodes, then P ped nodes
navi nodes           14 x V
links                4 x L     UINT16 target area, UINT16 target node
filler               768       ignored (0xFFFF 0x0000 repeats)
navi links           2 x L     ignored, except for validation
link lengths         L         UINT8, informational only
intersection flags   L         ignored
tail filler          384       ignored
===================  ========  ===============================================

Path-node coordinates are INT16 world units divided by 8. Unlisted byte ranges
are validated (total size) but not interpreted; a size mismatch fails loudly
instead of producing shifted features.

Typical offline use::

    graph = RoadGraph.load("D:/games/GTA San Andreas/data/paths")
    features, info = graph.road_features(x, y, heading_rad)

``road_features`` returns the fixed-order feature tuple consumed by the v3
dataset (see :func:`road_feature_names`), plus diagnostics.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .perception import ProtocolError

# Header is 5 little-endian INT32 counts: N, C (vehicle), P (ped), V (navi), L.
_HEADER_FIELDS = (4, 4, 4, 4, 4)
PATH_NODE_SIZE = 28
NAVI_NODE_SIZE = 14
LINK_SIZE = 4
NAVI_LINK_SIZE = 2
LINK_LENGTH_SIZE = 1
INTERSECTION_SIZE = 1
# See NaviMap.light_ahead: a light link may end this far short of its junction.
# 13 m: the gap at (941, -1324) is 11.8 m; links LEAVING a junction there reach
# the next one only after 15 m.
LIGHT_JUNCTION_REACH_M = 13.0
FILLER_BYTES = 768
TAIL_BYTES = 384
FILE_NAME_PATTERN = re.compile(r"nodes(\d+)\.dat", re.IGNORECASE)

#: Convert INT16 node coordinate units to world metres (documented as /8).
NODE_UNIT_DIVISOR = 8.0

# A car whose nearest node is farther than this is treated as off-road.
DEFAULT_ON_ROAD_METRES = 20.0
#: Lateral offset (metres) scaled to a [-1, 1] feature.
ROAD_OFFSET_NORMALISER = 10.0
#: Curvature (radians) scaled to a [-1, 1] feature; 45 degrees -> 0.5.
CURVATURE_NORMALISER = math.radians(90.0)


def road_feature_names(near_metres: float = 25.0, far_metres: float = 60.0) -> tuple[str, ...]:
    """The v3 road-graph feature contract, appended after the v2 columns.

    Names bake the curve-scan depths in, so a dataset built with different
    depths fails the name-by-name contract check in :mod:`src.gta_sa.merge`
    instead of silently mixing semantics.
    """
    return (
        "road_on",
        "road_offset_norm",
        "road_dir_err",
        f"road_curv_near_{int(near_metres)}m",
        f"road_curv_far_{int(far_metres)}m",
        f"road_curv_signed_{int(far_metres)}m",
    )


@dataclass(frozen=True)
class PathNode:
    """One decoded path-node record (either vehicle or ped range)."""

    area: int
    index: int           # index into this area file's full path-node array
    x: float
    y: float
    z: float
    link_id: int         # starting index into the same file's link array
    node_id: int
    path_width: float    # already divided by 8
    node_type: int       # byte +0x17 (flood-fill / category); informational
    flags: int           # low 4 bits: link count


@dataclass(frozen=True)
class LinkTarget:
    area: int
    node: int            # index into the target area's path-node array


@dataclass
class AreaNodes:
    area: int
    vehicle_count: int
    total_count: int
    nodes: list[PathNode]
    links: list[LinkTarget]

    def is_vehicle_node(self, node: PathNode) -> bool:
        return node.index < self.vehicle_count

    def links_of(self, node: PathNode) -> list[LinkTarget]:
        count = node.flags & 0xF
        return self.links[node.link_id:node.link_id + count]


@dataclass(frozen=True)
class CurvatureResult:
    """Turn values found along the greedy forward walk from a node."""

    turns_rad: tuple[float, ...]     # per node passed, signed
    turn_distances: tuple[float, ...]  # distance from the start node to that turning node
    coast_metres: float              # total walkable distance before the cut-off


class RoadGraph:
    """All NODES*.DAT areas, linkable, queryable offline."""

    def __init__(self, areas: dict[int, AreaNodes]):
        self.areas = areas
        self._near_cache: dict[tuple[int, int], tuple[PathNode, float]] = {}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, paths_dir: str | Path, areas: Optional[Sequence[int]] = None) -> "RoadGraph":
        directory = Path(paths_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"paths directory not found: {directory}")
        found: dict[int, Path] = {}
        for entry in sorted(directory.iterdir()):
            match = FILE_NAME_PATTERN.fullmatch(entry.name)
            if match:
                found[int(match.group(1))] = entry
        if not found:
            raise FileNotFoundError(f"no nodes%d.dat files in {directory}")
        loaded = {}
        for area, path in sorted(found.items()):
            if areas is not None and area not in areas:
                continue
            loaded[area] = _load_area_file(area, path)
        if not loaded:
            raise FileNotFoundError(f"none of the requested areas {list(areas)} present in {directory}")
        return cls(loaded)

    # ------------------------------------------------------------- geometry
    def nodes(self, vehicle_only: bool = True) -> list[PathNode]:
        """All graph nodes of every loaded area, vehicle range first."""
        out = []
        for area in sorted(self.areas):
            area_nodes = self.areas[area]
            for node in area_nodes.nodes:
                if not vehicle_only or area_nodes.is_vehicle_node(node):
                    out.append(node)
        return out

    def node_by_identity(self, area: int, index: int) -> Optional[PathNode]:
        area_nodes = self.areas.get(area)
        if area_nodes is None or index < 0 or index >= len(area_nodes.nodes):
            return None
        return area_nodes.nodes[index]

    def nearest_node(self, x: float, y: float, vehicle_only: bool = True) -> tuple[PathNode, float]:
        """Nearest node to a world point (linear scan; the graphs are small)."""
        best, best_dist = None, float("inf")
        for node in self.nodes(vehicle_only=vehicle_only):
            distance = math.hypot(node.x - x, node.y - y)
            if distance < best_dist:
                best, best_dist = node, distance
        if best is None:
            raise RuntimeError("graph has no nodes")
        return best, best_dist

    def _outgoing_direction(self, area: AreaNodes, node: PathNode) -> tuple[float, float] | None:
        """Mean unit direction of a node's outgoing links (its travel direction)."""
        direction = []
        for target in area.links_of(node):
            target_node = self.node_by_identity(target.area, target.node)
            if target_node is None:
                continue
            dx, dy = target_node.x - node.x, target_node.y - node.y
            length = math.hypot(dx, dy)
            if length < 0.5:
                continue
            direction.append((dx / length, dy / length))
        if not direction:
            return None
        mean_x = math.fsum(d[0] for d in direction)
        mean_y = math.fsum(d[1] for d in direction)
        norm = math.hypot(mean_x, mean_y)
        if norm < 1e-9:
            return None
        return (mean_x / norm, mean_y / norm)

    # ------------------------------------------------------------ curvature
    def curvature_ahead(
        self,
        start: PathNode,
        heading_rad: Optional[float] = None,
        max_metres: float = 60.0,
        max_steps: int = 64,
    ) -> CurvatureResult:
        """Greedy walk along outgoing links, recording the turn at each node.

        The walk starts along the outgoing link best aligned with ``heading``
        (or the node's mean direction when no heading is given), then always
        picks the outgoing link most aligned with the incoming direction.
        Turns are signed: positive is a LEFT turn (counter-clockwise from the
        incoming direction, matching the left-positive convention the
        perception channel already uses). Cycle-safe via a visited set.
        """
        area = self.areas[start.area]
        direction = self._outgoing_direction(area, start)
        links = area.links_of(start)
        if heading_rad is not None and links:
            hx, hy = math.sin(heading_rad), math.cos(heading_rad)
            best_score, best_dir = -float("inf"), direction
            for target in links:
                target_node = self.node_by_identity(target.area, target.node)
                if target_node is None:
                    continue
                dx, dy = target_node.x - start.x, target_node.y - start.y
                length = math.hypot(dx, dy)
                if length < 0.5:
                    continue
                score = (dx * hx + dy * hy) / length
                if score > best_score:
                    best_score, best_dir = score, (dx / length, dy / length)
            if best_dir is not None:
                direction = best_dir
        if direction is None:
            return CurvatureResult((), (), 0.0)

        turns: list[float] = []
        turn_distances: list[float] = []
        visited: set[tuple[int, int]] = {(start.area, start.index)}
        travelled = 0.0
        current = start
        edge_dir: Optional[tuple[float, float]] = direction        # incoming edge of the NEXT hop
        first_hop = True
        for _ in range(max_steps):
            area = self.areas[current.area]
            next_node, next_dir = None, None
            best_dot = -float("inf")
            for target in area.links_of(current):
                target_node = self.node_by_identity(target.area, target.node)
                if target_node is None or (target.area, target.node) in visited:
                    continue
                dx, dy = target_node.x - current.x, target_node.y - current.y
                length = math.hypot(dx, dy)
                if length < 0.5:
                    continue
                unit = (dx / length, dy / length)
                dot = unit[0] * edge_dir[0] + unit[1] * edge_dir[1]
                if dot > best_dot:
                    best_dot = dot
                    next_node, next_dir = target_node, unit
            if next_node is None:
                break
            # Signed turn at the node we are LEAVING, between the incoming
            # edge and the outgoing edge; positive = left turn (counter-
            # clockwise, y-up world frame). The first hop has no incoming
            # edge - its direction came from the heading - so it records no
            # turn: pairing the heading with its own choice is a constant 0,
            # not road information.
            if not first_hop:
                cross = edge_dir[0] * next_dir[1] - edge_dir[1] * next_dir[0]
                dot = edge_dir[0] * next_dir[0] + edge_dir[1] * next_dir[1]
                turns.append(math.atan2(cross, dot))
                turn_distances.append(travelled)
            travelled += math.hypot(next_node.x - current.x, next_node.y - current.y)
            visited.add((next_node.area, next_node.index))
            current = next_node
            edge_dir = next_dir
            first_hop = False
            if travelled >= max_metres:
                break
        return CurvatureResult(tuple(turns), tuple(turn_distances), travelled)

    # ------------------------------------------------------------- features
    def road_features(
        self,
        x: float,
        y: float,
        heading_rad: float,
        near_metres: float = 25.0,
        far_metres: float = 60.0,
        on_road_metres: float = DEFAULT_ON_ROAD_METRES,
    ) -> tuple[tuple[float, ...], dict]:
        """The fixed-order v3 road-feature tuple (appended after v2 columns).

        Every value is in [-1, 1]. When the car is off-road, ``road_on`` is 0
        and the remaining five terms are 0: the feature value cannot encode a
        direction the graph does not have.
        """
        node, distance = self.nearest_node(x, y, vehicle_only=True)
        on_road = 1.0 if distance <= on_road_metres else 0.0
        if not on_road:
            zeros = tuple([0.0] * 6)
            return zeros, {"on_road": False, "node_distance": distance}

        area = self.areas[node.area]
        direction = self._outgoing_direction(area, node)
        offset, dir_err = 0.0, 0.0
        if direction is not None:
            # Car relative to the node, projected on the node's left axis.
            # left axis = travel direction rotated 90 deg counter-clockwise;
            # for a node heading north (0, 1) the left axis is (-1, 0), west,
            # so a car west of the node gets a positive (left-side) offset.
            car_dx, car_dy = x - node.x, y - node.y
            left_axis_x, left_axis_y = -direction[1], direction[0]
            offset = car_dx * left_axis_x + car_dy * left_axis_y
            hx, hy = math.sin(heading_rad), math.cos(heading_rad)
            dir_err = math.atan2(
                hx * direction[1] - hy * direction[0],
                hx * direction[0] + hy * direction[1],
            )
        curvature = self.curvature_ahead(node, heading_rad=heading_rad, max_metres=far_metres)
        near_turns = [t for t, d in zip(curvature.turns_rad, curvature.turn_distances) if d <= near_metres]
        far_turns = curvature.turns_rad
        max_abs = max((abs(t) for t in far_turns), default=0.0)
        near_max = max((abs(t) for t in near_turns), default=0.0)
        mean_signed = math.fsum(far_turns) / len(far_turns) if far_turns else 0.0

        features = (
            on_road,
            _clip(offset / ROAD_OFFSET_NORMALISER),
            _clip(math.sin(dir_err)),
            _clip(near_max / CURVATURE_NORMALISER),
            _clip(max_abs / CURVATURE_NORMALISER),
            _clip(mean_signed / CURVATURE_NORMALISER),
        )
        info = {
            "on_road": True,
            "node_distance": distance,
            "node_area": node.area,
            "node_index": node.index,
            "node_direction": direction,
            "dir_err_rad": dir_err,
            "coast_metres": curvature.coast_metres,
        }
        return features, info


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _load_area_file(area: int, path: Path) -> AreaNodes:
    data = path.read_bytes()
    counts = struct.unpack("<5i", data[:20])
    total, vehicle_count, ped_count, navi_count, link_count = counts
    if total != vehicle_count + ped_count:
        raise ProtocolError(
            f"{path.name}: header path-node count {total} != vehicle {vehicle_count} + ped {ped_count}"
        )
    expected = (
        20
        + PATH_NODE_SIZE * total
        + NAVI_NODE_SIZE * navi_count
        + LINK_SIZE * link_count
        + FILLER_BYTES
        + NAVI_LINK_SIZE * link_count
        + LINK_LENGTH_SIZE * link_count
        + INTERSECTION_SIZE * link_count
        + TAIL_BYTES
    )
    if len(data) != expected:
        raise ProtocolError(
            f"{path.name}: size {len(data)} does not match the verified layout ({expected} bytes); "
            "the parser would read shifted records"
        )

    nodes = []
    offset = 20
    for index in range(total):
        (x, y, z, _heuristic, link_id, _area_id, node_id, path_width, node_type, flags) = struct.unpack_from(
            "<8xhhh hHHH BB I", data, offset
        )
        nodes.append(PathNode(
            area=area,
            index=index,
            x=x / NODE_UNIT_DIVISOR,
            y=y / NODE_UNIT_DIVISOR,
            z=z / NODE_UNIT_DIVISOR,
            link_id=link_id,
            node_id=node_id,
            path_width=path_width / NODE_UNIT_DIVISOR,
            node_type=node_type,
            flags=flags,
        ))
        offset += PATH_NODE_SIZE
    offset += NAVI_NODE_SIZE * navi_count

    links = []
    for i in range(link_count):
        target_area, target_node = struct.unpack_from("<HH", data, offset)
        links.append(LinkTarget(area=target_area, node=target_node))
        offset += LINK_SIZE
    offset += FILLER_BYTES + NAVI_LINK_SIZE * link_count + LINK_LENGTH_SIZE * link_count
    return AreaNodes(area=area, vehicle_count=vehicle_count, total_count=total,
                     nodes=nodes, links=links)


# ------------------------------------------------------------ lanes / lights
#: The AI's lane width in metres (gta_sa.exe 1.0 US, 0x434900); see
#: reports/ghidra_perception_findings.md section 2.
LANE_WIDTH = 5.4
_GRID_METRES = 50.0


@dataclass(frozen=True)
class NaviLink:
    """One car road link (two path nodes) with its navi-node lane and light data.

    Navi record layout (14 bytes, same in memory and in NODES*.DAT): INT16 x, y
    (/8), UINT16 area, node, INT8 dir x, y (/100), byte +0xa median width (/8),
    byte +0xb bits 0-2 lanes along the navi direction, 3-5 lanes against it, bit 6
    light variant, byte +0xc bits 0-1 traffic-light group (0 none, 1, 2), bit 2
    railway crossing. ``right_lanes`` = the lanes along the navi direction (they lie
    on its right), ``left_lanes`` = the ones against it. Until 2026-12-22 the two were
    read swapped: invisible on 1 + 1 roads, but every one-way road (= each side of a
    4-lane road) ran backwards. The game's own drivers settled it: 172 of 183 links.
    """

    ax: float
    ay: float
    bx: float
    by: float
    x: float
    y: float
    dir_x: float
    dir_y: float
    width_byte: int
    left_lanes: int
    right_lanes: int
    light_group: int
    light_variant: bool
    train_crossing: bool
    # Path-node flag bit 8, "emergency vehicles only": the game's own traffic never uses these
    # links. They are the driveways, back alleys, dirt tracks and beach paths of the road map.
    closed: bool = False
    # Height of the two ends: roads cross above each other, so x, y alone do not say which one it is.
    az: float | None = None
    bz: float | None = None


@dataclass(frozen=True)
class LanePosition:
    """Where a car sits on its road link, relative to the way it is driving.

    ``left_m`` and every lane value are lateral offsets from the link's centre
    line, positive on the LEFT of the travel direction (the same convention as
    ``RoadFrame.left``). ``lane_centres`` are the centres of the lanes that carry
    traffic in the travel direction; empty means driving against a one-way road.
    """

    link: NaviLink
    travel_sign: int
    travel_x: float
    travel_y: float
    left_m: float
    dir_err_deg: float
    ahead_m: float            # navi point ahead of the car along travel (light stop line)
    lane_centres: tuple[float, ...]
    right_edge_m: float       # road edge on the right (negative left_m)
    left_edge_m: float        # road edge on the left
    two_way: bool
    wrong_way: bool


def lane_base_offset(link: NaviLink) -> float:
    """Lane-0 offset in lanes, right of the centre line (gta_sa.exe 0x44db00)."""
    if link.left_lanes == 0:
        return 0.5 - 0.5 * link.right_lanes
    if link.right_lanes == 0:
        return 0.5 - 0.5 * link.left_lanes
    return 0.5 + link.width_byte / 86.4


class NaviMap:
    """Offline lane/light lookup over every car road link in NODES*.DAT."""

    def __init__(self, links: list[NaviLink]):
        self.links = links
        self._ends: Optional[dict[tuple[int, int], list[NaviLink]]] = None
        self._grid: dict[tuple[int, int], list[int]] = {}
        for i, link in enumerate(links):
            x0, x1 = sorted((link.ax, link.bx))
            y0, y1 = sorted((link.ay, link.by))
            for gx in range(int(x0 // _GRID_METRES), int(x1 // _GRID_METRES) + 1):
                for gy in range(int(y0 // _GRID_METRES), int(y1 // _GRID_METRES) + 1):
                    self._grid.setdefault((gx, gy), []).append(i)

    @classmethod
    def load(cls, paths_dir: str | Path) -> "NaviMap":
        directory = Path(paths_dir)
        graph = RoadGraph.load(directory)
        # Lane records per area, and the file's own link -> record index (2026-12-22). Records
        # used to be matched to links by distance (6 m from the midpoint): 675 links, mostly
        # bends and junction approaches, found none and were holes in the map, where the
        # teacher and the route inputs lost the road.
        navis: dict[int, list[tuple]] = {}
        navi_index: dict[int, tuple[int, ...]] = {}
        for entry in sorted(directory.iterdir()):
            match = FILE_NAME_PATTERN.fullmatch(entry.name)
            if not match:
                continue
            data = entry.read_bytes()
            total, _vehicle, _ped, navi_count, link_count = struct.unpack("<5i", data[:20])
            base = 20 + PATH_NODE_SIZE * total
            records = []
            for i in range(navi_count):
                x, y, _area, _node, dx, dy, width, lanes, extra = struct.unpack_from(
                    "<hhHHbbBBB", data, base + NAVI_NODE_SIZE * i)
                records.append((x / NODE_UNIT_DIVISOR, y / NODE_UNIT_DIVISOR,
                                dx / 100.0, dy / 100.0, width, lanes, extra))
            navis[int(match[1])] = records
            navi_index[int(match[1])] = struct.unpack_from(
                f"<{link_count}H", data,
                base + NAVI_NODE_SIZE * navi_count + LINK_SIZE * link_count + FILLER_BYTES)

        links = []
        for area in graph.areas.values():
            for node in area.nodes[:area.vehicle_count]:
                for k, target in enumerate(area.links_of(node)):
                    if target.node >= graph.areas.get(target.area, area).vehicle_count:
                        continue
                    other = graph.node_by_identity(target.area, target.node)
                    if other is None or (target.area, target.node) < (node.area, node.index):
                        continue
                    packed = navi_index[area.area][node.link_id + k]   # 6 bits area, 10 bits record
                    records = navis.get(packed >> 10, ())
                    if (packed & 1023) >= len(records):
                        continue
                    x, y, dx, dy, width, lanes, extra = records[packed & 1023]
                    links.append(NaviLink(
                        ax=node.x, ay=node.y, bx=other.x, by=other.y, x=x, y=y,
                        dir_x=dx, dir_y=dy, width_byte=width,
                        left_lanes=(lanes >> 3) & 7, right_lanes=lanes & 7,
                        light_variant=bool(lanes & 0x40), light_group=extra & 3,
                        train_crossing=bool(extra & 4),
                        closed=bool((node.flags | other.flags) >> 8 & 1), az=node.z, bz=other.z,
                    ))
        return cls(links)

    def locate(self, x: float, y: float, forward_x: float, forward_y: float,
               max_metres: float = 15.0, prefer: Optional[NaviLink] = None,
               prefer_metres: float = 4.0) -> Optional[LanePosition]:
        """The link the car is driving on, preferring links aligned with its heading.

        ``prefer`` (the link of the previous frame) gets a ``prefer_metres`` head
        start, so at bends and junctions the match does not flip to a crossing
        link the moment it scores marginally better.
        """
        fnorm = math.hypot(forward_x, forward_y)
        if fnorm < 1e-6:
            return None
        fx, fy = forward_x / fnorm, forward_y / fnorm
        best = None
        gx, gy = int(x // _GRID_METRES), int(y // _GRID_METRES)
        for cx in (gx - 1, gx, gx + 1):
            for cy in (gy - 1, gy, gy + 1):
                for i in self._grid.get((cx, cy), ()):
                    link = self.links[i]
                    sx, sy = link.bx - link.ax, link.by - link.ay
                    length2 = sx * sx + sy * sy
                    if length2 < 1e-6:
                        continue
                    t = max(0.0, min(1.0, ((x - link.ax) * sx + (y - link.ay) * sy) / length2))
                    d = math.hypot(x - link.ax - t * sx, y - link.ay - t * sy)
                    if d > max_metres:
                        continue
                    align = abs(fx * sx + fy * sy) / math.sqrt(length2)
                    score = d + 10.0 * (1.0 - align)
                    if link is prefer:
                        score -= prefer_metres
                    if best is None or score < best[0]:
                        best = (score, link)
        if best is None:
            return None
        return self._position(best[1], x, y, fx, fy)

    def _links_at(self, x: float, y: float) -> list[NaviLink]:
        if self._ends is None:
            self._ends = {}
            for link in self.links:
                for ex, ey in ((link.ax, link.ay), (link.bx, link.by)):
                    self._ends.setdefault((round(ex * 2), round(ey * 2)), []).append(link)
        return self._ends.get((round(x * 2), round(y * 2)), [])

    def _next_link(self, link: NaviLink, exit_x: float, exit_y: float, hx: float, hy: float):
        """The road to continue on at a node: the straightest one, but never one
        that is one-way against us while another way on exists (freeroam drove
        into one-way streets the wrong way at the "straightest" choice). A driveway or
        alley (``closed``) is only taken when no street turns off there: at 73 Los Santos
        junctions it lies straight ahead (2026-12-23).

        Returns (straightness, link, far_x, far_y, dir_x, dir_y, length) or None.
        """
        best, best_key = None, None
        for nxt in self._links_at(exit_x, exit_y):
            if nxt is link:
                continue
            far_x, far_y = (nxt.bx, nxt.by) if math.hypot(nxt.ax - exit_x, nxt.ay - exit_y) < 0.6 else (nxt.ax, nxt.ay)
            length = math.hypot(far_x - exit_x, far_y - exit_y)
            if length < 1e-3:
                continue
            dx, dy = (far_x - exit_x) / length, (far_y - exit_y) / length
            straight = dx * hx + dy * hy
            along_navi = nxt.dir_x * dx + nxt.dir_y * dy >= 0
            wrong_way = (nxt.right_lanes if along_navi else nxt.left_lanes) == 0
            key = straight - (2.0 if wrong_way else 0.0) - (1.5 if nxt.closed else 0.0)
            if best_key is None or key > best_key:
                best, best_key = (straight, nxt, far_x, far_y, dx, dy, length), key
        return best

    def turn_ahead(self, position: LanePosition, x: float, y: float, metres: float = 30.0) -> float:
        """Signed change of road heading over the next ``metres`` (degrees, + = left).

        Follows the road graph from the end of the current link, link by link,
        taking the straightest continuation at junctions (the route is unknown
        here), so sharp corners are seen in full.
        """
        start_x, start_y = position.travel_x, position.travel_y
        link = position.link
        if (link.bx - link.ax) * start_x + (link.by - link.ay) * start_y >= 0:
            exit_x, exit_y = link.bx, link.by
        else:
            exit_x, exit_y = link.ax, link.ay
        remaining = metres - math.hypot(exit_x - x, exit_y - y)
        hx, hy = start_x, start_y
        while remaining > 0:
            best = self._next_link(link, exit_x, exit_y, hx, hy)
            if best is None or best[0] < -0.2:   # dead end or only a U-turn
                break
            _, link, exit_x, exit_y, hx, hy, length = best
            remaining -= length
        return math.degrees(math.atan2(start_x * hy - start_y * hx, start_x * hx + start_y * hy))

    def _junction_within(self, link: NaviLink, exit_x: float, exit_y: float, tx: float, ty: float,
                         metres: float) -> bool:
        """A node where 3+ links meet at ``exit`` or within ``metres`` further along the path."""
        gone = 0.0
        for _ in range(8):
            if len(self._links_at(exit_x, exit_y)) >= 3:
                return True
            best = self._next_link(link, exit_x, exit_y, tx, ty)
            if best is None:
                return False
            _, link, exit_x, exit_y, tx, ty, length = best
            gone += length
            if gone > metres:
                return False
        return False

    def light_ahead(self, position: LanePosition, x: float, y: float,
                    max_m: float = 60.0) -> Optional[tuple[int, float]]:
        """(signal group, metres to its light point) of the first light on the path ahead.

        Walks the same straightest, right-way path as :meth:`lane_point_ahead`.
        A light link's point (its navi point, ~7 m before the junction node) only
        counts when the car is heading INTO the junction: a node where 3+ links
        meet must come at the link's far end in the travel direction or within
        LIGHT_JUNCTION_REACH_M after it. Some light links end one short link
        before the junction (941, -1324): the teacher drove through those reds
        and the camera policy, which saw them, was taught to go (2026-11-24). The same two-way
        link also carries traffic leaving the junction, which has no light.
        """
        link, tx, ty = position.link, position.travel_x, position.travel_y
        cx, cy = link.x, link.y
        s = tx * (x - cx) + ty * (y - cy)                   # navi point is at s = 0
        if (link.bx - link.ax) * tx + (link.by - link.ay) * ty >= 0:
            exit_x, exit_y = link.bx, link.by
        else:
            exit_x, exit_y = link.ax, link.ay
        end = tx * (exit_x - cx) + ty * (exit_y - cy)
        travelled = 0.0
        for _ in range(32):
            if (link.light_group in (1, 2) and s <= 0.0 <= end
                    and self._junction_within(link, exit_x, exit_y, tx, ty, LIGHT_JUNCTION_REACH_M)):
                return link.light_group, travelled - s
            travelled += end - s                 # negative when past this link's end (see above)
            if travelled > max_m:
                return None
            best = self._next_link(link, exit_x, exit_y, tx, ty)
            if best is None or best[0] < -0.2:
                return None
            _, link, far_x, far_y, dx, dy, _ = best
            dnorm = math.hypot(link.dir_x, link.dir_y) or 1.0
            tx, ty = link.dir_x / dnorm, link.dir_y / dnorm
            if tx * dx + ty * dy < 0:
                tx, ty = -tx, -ty
            cx, cy = link.x, link.y
            s = tx * (exit_x - cx) + ty * (exit_y - cy)
            end = tx * (far_x - cx) + ty * (far_y - cy)
            exit_x, exit_y = far_x, far_y
        return None

    def road_ahead_m(self, position: LanePosition, x: float, y: float, metres: float) -> float:
        """How far the road continues ahead, up to ``metres`` (less = it ends: dead end, map gap)."""
        self.lane_point_ahead(position, x, y, metres, 0.0)
        return self._last_reach_m

    def lane_point_ahead(self, position: LanePosition, x: float, y: float, metres: float,
                         lane_left: float) -> tuple[float, float]:
        """World point ``metres`` along the road ahead, ``lane_left`` m left of its centre line.

        Follows the same straightest continuation as :meth:`turn_ahead`, link by
        link along each link's navi centre line, so a sharp corner shows up where
        it is instead of spread over the look-ahead distance.
        """
        link, tx, ty = position.link, position.travel_x, position.travel_y
        cx, cy = link.x, link.y
        s = tx * (x - cx) + ty * (y - cy)                   # car along this centre line
        if (link.bx - link.ax) * tx + (link.by - link.ay) * ty >= 0:
            exit_x, exit_y = link.bx, link.by
        else:
            exit_x, exit_y = link.ax, link.ay
        end = tx * (exit_x - cx) + ty * (exit_y - cy)
        remaining = metres
        for _ in range(32):
            if end - s >= remaining:
                break
            # Past the link's end (the matcher keeps the previous link for a few
            # metres) counts negative: clamping it at 0 froze the distance to a
            # light for ~0.5 s and the teacher ran reds (2026-11-24).
            remaining -= end - s
            best = self._next_link(link, exit_x, exit_y, tx, ty)
            if best is None or best[0] < -0.2:
                s = end                                      # road ends: aim at its end
                self._last_reach_m = metres - remaining
                remaining = 0.0
                along = s
                return cx + tx * along - ty * lane_left, cy + ty * along + tx * lane_left
            _, link, far_x, far_y, dx, dy, _ = best
            dnorm = math.hypot(link.dir_x, link.dir_y) or 1.0
            nx, ny = link.dir_x / dnorm, link.dir_y / dnorm
            if nx * dx + ny * dy < 0:
                nx, ny = -nx, -ny
            tx, ty, cx, cy = nx, ny, link.x, link.y
            s = tx * (exit_x - cx) + ty * (exit_y - cy)
            end = tx * (far_x - cx) + ty * (far_y - cy)
            exit_x, exit_y = far_x, far_y
        self._last_reach_m = metres
        along = s + remaining
        return cx + tx * along - ty * lane_left, cy + ty * along + tx * lane_left

    @staticmethod
    def _position(link: NaviLink, x: float, y: float, fx: float, fy: float) -> LanePosition:
        dnorm = math.hypot(link.dir_x, link.dir_y) or 1.0
        nx, ny = link.dir_x / dnorm, link.dir_y / dnorm
        sign = 1 if fx * nx + fy * ny >= 0 else -1
        tx, ty = nx * sign, ny * sign
        vx, vy = x - link.x, y - link.y
        left_m = tx * vy - ty * vx
        # Same sign as RoadFrame.dir_err_deg: positive when turned clockwise of travel.
        dir_err = -math.degrees(math.atan2(tx * fy - ty * fx, tx * fx + ty * fy))
        two_way = link.left_lanes > 0 and link.right_lanes > 0
        # Right-hand traffic: lanes on the right of the navi direction carry traffic
        # along it. One-way roads only carry traffic one way.
        travel = link.right_lanes if sign > 0 else link.left_lanes
        opposite = link.left_lanes if sign > 0 else link.right_lanes
        base = lane_base_offset(link)
        centres = tuple(-(base + i) * LANE_WIDTH for i in range(travel))
        if two_way:
            right_edge = -(base + travel - 0.5) * LANE_WIDTH
            left_edge = (base + opposite - 0.5) * LANE_WIDTH
        else:
            lanes = max(link.left_lanes, link.right_lanes)
            right_edge = -0.5 * lanes * LANE_WIDTH
            left_edge = 0.5 * lanes * LANE_WIDTH
        return LanePosition(
            link=link, travel_sign=sign, travel_x=tx, travel_y=ty,
            left_m=left_m, dir_err_deg=dir_err, ahead_m=tx * (link.x - x) + ty * (link.y - y),
            lane_centres=centres, right_edge_m=right_edge, left_edge_m=left_edge,
            two_way=two_way, wrong_way=travel == 0,
        )


# ---------------------------------------------------------------- regions
_ZONE_FIELDS = re.compile(r"\s*(.+?),\s*(.+),\s*(.+),\s*(.+),\s*(.+),\s*(.+),\s*(.+),\s*(.+),\s*(.+)(?:,\s*(.*))?")
MAP_ZON = "map.zon"
INFO_ZON = "info.zon"
# SA island ids in the zone files: 1 = Los Santos, 2 = San Fierro, 3 = Las Venturas.
ISLAND_LOS_SANTOS = 1


@dataclass(frozen=True)
class Zone:
    name: str
    x1: float
    y1: float
    z1: float
    x2: float
    y2: float
    z2: float
    island: int
    source: str


class RegionMap:
    """Zone boxes from data/map.zon (+ info.zon for zone names) for filtering.

    Verified on the shipped files: map.zon's 9th field IS the island id
    (LA01/LA02 = 1, SF01..03 = 2, Vegas = 3). info.zon's 9th field is
    uniformly 1 in this SA install and is therefore NOT an island id; those
    rows are kept for zone NAMES only and never used for island lookup.
    """

    def __init__(self, map_zones: tuple[Zone, ...], named_zones: tuple[Zone, ...] = ()):
        self.map_zones = map_zones
        self.named_zones = named_zones
        self.zones = map_zones + named_zones

    @classmethod
    def load(cls, data_dir: str | Path) -> "RegionMap":
        directory = Path(data_dir)
        map_zones = _read_zon_file(directory / MAP_ZON, MAP_ZON)
        named = _read_zon_file(directory / INFO_ZON, INFO_ZON)
        if not map_zones:
            raise FileNotFoundError(f"no usable map.zon boxes in {directory}")
        return cls(map_zones, named)

    def island_of(self, x: float, y: float) -> Optional[int]:
        """Island id of a world point (map.zon boxes), or None when outside all."""
        for zone in self.map_zones:
            if zone.x1 <= x <= zone.x2 and zone.y1 <= y <= zone.y2:
                return zone.island
        return None

    def zone_name_of(self, x: float, y: float) -> Optional[str]:
        """First named zone (info.zon, else map.zon) containing the point."""
        for zone in self.named_zones + self.map_zones:
            if zone.x1 <= x <= zone.x2 and zone.y1 <= y <= zone.y2:
                return zone.name
        return None

    def is_los_santos(self, x: float, y: float) -> bool:
        return self.island_of(x, y) == ISLAND_LOS_SANTOS


def _read_zon_file(path: Path, source: str) -> list[Zone]:
    if not path.is_file():
        return []
    zones = []
    lines = path.read_text(encoding="latin-1").splitlines()
    if lines and lines[0].strip().lower() == "zone":
        lines = lines[1:]
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.lower() == "end":
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 10:
            continue  # header/noise lines are skipped, not invented into data
        name = parts[0]
        try:
            x1, y1, z1, x2, y2, z2, island = (float(p) for p in parts[2:9])
        except ValueError:
            continue
        zones.append(Zone(name=name, x1=min(x1, x2), y1=min(y1, y2), z1=z1,
                          x2=max(x1, x2), y2=max(y1, y2), z2=z2,
                          island=int(island), source=source))
    return zones


def summary(graph: "RoadGraph") -> dict:
    """Counts for an offline review of a loaded graph."""
    vehicle = sum(1 for node in graph.nodes(vehicle_only=True))
    total = sum(len(area.nodes) for area in graph.areas.values())
    links = sum(len(area.links) for area in graph.areas.values())
    return {"areas": len(graph.areas), "nodes": total, "vehicle_nodes": vehicle, "links": links}


def main(argv: Optional[list[str]] = None) -> None:
    """CLI: verify a real NODES**.DAT set parses and report region coverage."""
    import argparse

    parser = argparse.ArgumentParser(description="Offline GTA SA path-node graph review")
    parser.add_argument("--paths-dir", required=True, help="game data/paths directory")
    parser.add_argument("--data-dir", help="game data directory (for info.zon / map.zon)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    graph = RoadGraph.load(args.paths_dir)
    stats = summary(graph)
    radius_buckets: dict[float, float] = {}
    if args.data_dir:
        regions = RegionMap.load(args.data_dir)
        stats["zones"] = {}
        for name in sorted({zone.name for zone in regions.zones}):
            stats["zones"][name] = sum(1 for z in regions.zones if z.name == name)
        # Region coverage of the graph itself: how many car nodes fall inside
        # each island per the zone data (the training-subset filter in action).
        counts: dict[int, int] = {}
        for node in graph.nodes(vehicle_only=True):
            island = regions.island_of(node.x, node.y)
            if island is None:
                counts[-1] = counts.get(-1, 0) + 1
            else:
                counts[island] = counts.get(island, 0) + 1
        stats["nodes_per_island"] = {str(k): v for k, v in sorted(counts.items())}
    if args.json:
        print(json.dumps(stats, indent=2, default=str))
    else:
        for key, value in stats.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

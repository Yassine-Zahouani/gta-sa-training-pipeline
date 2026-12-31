"""What the ground is made of at any map point, read offline from the game's own files.

The road map (NODES*.DAT) has no surface field, so spawns could stand on driveways, dirt or a
beach path (user reports 2026-12-09, -21, -23). The collision files do know: every ground
triangle names its material (surfaces.py). This reads the placements (*.ipl, text and binary) and the
collision meshes (*.col inside gta3.img); nothing is written and the game need not run.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

CELL_M = 20.0
SECTOR = 2048


def _img_entries(img) -> dict[str, tuple[int, int]]:
    magic, count = struct.unpack("<4sI", img.read(8))
    if magic != b"VER2":
        raise ValueError("not a VER2 .img archive")
    raw = img.read(32 * count)
    out = {}
    for i in range(count):
        offset, size, _, name = struct.unpack_from("<IHH24s", raw, 32 * i)
        out[name.split(b"\0")[0].decode("latin-1").lower()] = (offset * SECTOR, size * SECTOR)
    return out


def parse_col(data: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (triangles [n, 3, 3] in model space, material [n]) for every mesh in a .col archive."""
    out, pos = {}, 0
    while pos + 32 <= len(data):
        magic, size, name, _ = struct.unpack_from("<4sI22sH", data, pos)
        if magic not in (b"COLL", b"COL2", b"COL3"):
            break
        name = name.split(b"\0")[0].decode("latin-1").lower()
        verts = faces = mats = None
        if magic == b"COLL":
            p = pos + 72
            n, = struct.unpack_from("<I", data, p); p += 4 + 20 * n
            n, = struct.unpack_from("<I", data, p); p += 4
            n, = struct.unpack_from("<I", data, p); p += 4 + 28 * n
            n, = struct.unpack_from("<I", data, p); p += 4
            verts = np.frombuffer(data, "<f4", 3 * n, p).reshape(-1, 3); p += 12 * n
            n, = struct.unpack_from("<I", data, p); p += 4
            if n:
                f = np.frombuffer(data, np.dtype([("v", "<u4", 3), ("m", "u1"), ("r", "u1", 3)]), n, p)
                faces, mats = f["v"], f["m"]
        else:
            n = struct.unpack_from("<HHH", data, pos + 72)[2]
            off_verts, off_faces = struct.unpack_from("<II", data, pos + 72 + 24)
            if n:
                f = np.frombuffer(data, np.dtype([("v", "<u2", 3), ("m", "u1"), ("l", "u1")]), n, pos + 4 + off_faces)
                faces, mats = f["v"], f["m"]
                verts = np.frombuffer(data, "<i2", 3 * (int(faces.max()) + 1), pos + 4 + off_verts).reshape(-1, 3) / 128.0
        if faces is not None and len(faces):
            out[name] = (verts[faces.astype(np.int64)].astype(np.float32), mats.copy())
        pos += 8 + size
    return out


def _placements(game: Path, img, entries) -> list[tuple[str, tuple, tuple]]:
    names, out = {}, []
    maps = game / "data" / "maps"
    for ide in maps.rglob("*.[iI][dD][eE]"):
        section = None
        for line in ide.read_text(encoding="latin-1").splitlines():
            line = line.strip()
            if line in ("objs", "tobj", "anim"):
                section = line
            elif line == "end":
                section = None
            elif section and line and line[0] != "#":
                part = [s.strip() for s in line.split(",")]
                names[int(part[0])] = part[1].lower()
    for ipl in maps.rglob("*.[iI][pP][lL]"):
        section = None
        for line in ipl.read_text(encoding="latin-1").splitlines():
            line = line.strip()
            if line == "inst":
                section = line
            elif line == "end":
                section = None
            elif section and line and line[0] != "#":
                part = [s.strip() for s in line.split(",")]
                if int(part[2]) & 0xFF in (0, 13):         # the outside world, not house interiors
                    out.append((part[1].lower(), tuple(map(float, part[3:6])), tuple(map(float, part[6:10]))))
    for name, (offset, size) in entries.items():
        if not name.endswith(".ipl"):
            continue
        img.seek(offset)
        data = img.read(size)
        if data[:4] != b"bnry":
            continue
        count, start = struct.unpack_from("<I", data, 4)[0], struct.unpack_from("<I", data, 28)[0]
        for i in range(count):
            x, y, z, a, b, c, d, model, interior, _ = struct.unpack_from("<7f3i", data, start + 40 * i)
            if model in names and interior & 0xFF in (0, 13):
                out.append((names[model], (x, y, z), (a, b, c, d)))
    return out


def _turn(q: tuple) -> np.ndarray:
    """Rotation of an .ipl quaternion (x, y, z, w): the game stores the inverse rotation."""
    x, y, z, w = -q[0], -q[1], -q[2], q[3]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)


class GroundMap:
    def __init__(self, triangles: np.ndarray, materials: np.ndarray):
        self.tri, self.mat = triangles, materials
        low = np.floor(triangles[:, :, :2].min(1) / CELL_M).astype(int)
        high = np.floor(triangles[:, :, :2].max(1) / CELL_M).astype(int)
        self.cells: dict[tuple[int, int], list[int]] = {}
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(low.tolist(), high.tolist())):
            for cx in range(x0, x1 + 1):
                for cy in range(y0, y1 + 1):
                    self.cells.setdefault((cx, cy), []).append(i)

    @classmethod
    def load(cls, game: str | Path, box: tuple[float, float, float, float]) -> "GroundMap":
        """Ground of the box (x0, y0, x1, y1)."""
        game = Path(game)
        with open(game / "models" / "gta3.img", "rb") as img:
            entries = _img_entries(img)
            meshes = {}
            for name, (offset, size) in entries.items():
                if name.endswith(".col"):
                    img.seek(offset)
                    meshes.update(parse_col(img.read(size)))
            places = _placements(game, img, entries)
        x0, y0, x1, y1 = box
        tris, mats = [], []
        for name, at, q in places:
            if name not in meshes or not (x0 - 300 < at[0] < x1 + 300 and y0 - 300 < at[1] < y1 + 300):
                continue
            t, m = meshes[name]
            t = t @ _turn(q).T + np.array(at, np.float32)
            lo, hi = t.min(1), t.max(1)
            keep = (hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 1] > y0) & (lo[:, 1] < y1)
            tris.append(t[keep]); mats.append(m[keep])
        return cls(np.concatenate(tris), np.concatenate(mats))

    def at(self, x: float, y: float, z: float, reach: float = 4.0) -> tuple[int, float] | None:
        """(material id, height) of the ground nearest to height ``z``, or None within ``reach``."""
        index = self.cells.get((int(x // CELL_M), int(y // CELL_M)))
        if not index:
            return None
        t = self.tri[index]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
            v = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
            w = 1 - u - v
            height = u * a[:, 2] + v * b[:, 2] + w * c[:, 2]
        ok = (np.abs(d) > 1e-6) & (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4) & (np.abs(height - z) <= reach)
        if not ok.any():
            return None
        best = np.where(ok)[0][np.argmin(np.abs(height[ok] - z))]
        return int(self.mat[index[best]]), float(height[best])

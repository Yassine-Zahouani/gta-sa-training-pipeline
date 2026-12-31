"""Ground surface types from the game's own data\\surfinfo.dat.

Surface ids are the order of the entries in surfinfo.dat (0 = DEFAULT,
1 = TARMAC, …); gta_sa.exe compares the per-wheel surface bytes against those
same ids (e.g. 0x27 = WATER_SHALLOW, 0xB2 = RAILTRACK in 0x6a4af0 / 0x6b1880).
The adhesion-group column cannot be used to tell road from off-road (DIRT and
PAVEMENT are both "ROAD" there), so driving classes come from the names.
"""
from __future__ import annotations

from pathlib import Path

ROAD = "road"
SIDEWALK = "sidewalk"
OFFROAD = "offroad"
OTHER = "other"   # objects the wheel touched (lamp post, fence, car …): not ground

_ROAD_NAMES = frozenset({
    "DEFAULT", "TARMAC", "TARMAC_FUCKED", "TARMAC_REALLYFUCKED", "FUCKED_CONCRETE",
    "PAINTED_GROUND", "CONCRETE_BEACH", "P_CONCRETE", "P_CONCRETELITTER", "FLOORCONCRETE",
    "P_INDUSTRIAL", "P_DOCKLANDS", "P_INDUSTJETTY", "P_AIRPORTGRND", "THICK_METAL_PLATE",
    "FLOORMETAL",
})
_SIDEWALK_NAMES = frozenset({"PAVEMENT", "PAVEMENT_FUCKED"})
_OFFROAD_PREFIXES = (
    "GRAVEL", "GRASS", "GOLFGRASS", "STEEP_", "FLOWERBED", "MEADOW", "WASTEGROUND",
    "WOODLANDGROUND", "VEGETATION", "MUD_", "DIRT", "SAND_", "ROCK_", "WATER_", "CORNFIELD",
    "PARKGRASS", "RAILTRACK", "P_SAND", "P_GRASS", "P_WOOD", "P_ROADSIDE", "P_FLOWERBED",
    "P_WASTEGROUND", "P_UNDERWATER", "P_RIVER", "P_RUBBLE", "P_MOUNTAIN", "P_MARSH", "P_BUSHY",
    "P_DIRT", "P_FOREST", "P_FORREST", "P_DESERT", "P_SPARSE", "P_BUILDINGSITE", "P_JUNKYARD",
    "P_DUMP", "P_CACTUS", "P_CORNFIELD", "P_SEAWEED",
)


def classify_surface(name: str) -> str:
    """Driving class of one surfinfo.dat surface name."""
    if name in _ROAD_NAMES:
        return ROAD
    if name in _SIDEWALK_NAMES:
        return SIDEWALK
    if name.startswith(_OFFROAD_PREFIXES):
        return OFFROAD
    return OTHER


def load_surface_names(data_dir: str | Path) -> list[str]:
    """Surface names indexed by surface id, read from <game>/data/surfinfo.dat."""
    names = []
    for line in (Path(data_dir) / "surfinfo.dat").read_text(encoding="latin-1").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        names.append(stripped.split()[0])
    return names

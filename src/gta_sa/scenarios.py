"""Canonical driving scenarios and route definitions for GTA SA RL.

Provides fixed, repeatable spawn locations, headings, and waypoint sequences
in Los Santos for reproducible evaluation and curriculum learning.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Sequence


@dataclasses.dataclass(frozen=True)
class Scenario:
    id: int
    name: str
    spawn_x: float
    spawn_y: float
    spawn_z: float
    spawn_heading: float  # GTA degrees, counter-clockwise: 0 = North, 90 = West, 180 = South, 270 = East
    waypoints: tuple[tuple[float, float], ...]
    description: str

    @property
    def total_route_length(self) -> float:
        """Calculate approximate route length in meters."""
        if len(self.waypoints) < 2:
            return 0.0
        total = 0.0
        for i in range(len(self.waypoints) - 1):
            dx = self.waypoints[i + 1][0] - self.waypoints[i][0]
            dy = self.waypoints[i + 1][1] - self.waypoints[i][1]
            total += math.hypot(dx, dy)
        return total


# ── Canonical Scenarios (Los Santos) ──────────────────────────────────────────
# Waypoints are the game's own car path nodes (data/Paths/NODES*.DAT), walked
# along two-way links so a right-hand lane exists the whole way. The previous
# hand-placed routes ran 14-30 m off the road network (median), so the game's
# nearest-node spawn landed on crossing streets and route progress never fired.
# Keep in sync with SCENARIOS in bridge/gtasa_control.js.
SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id=0,
        name="grove_street_corridor",
        spawn_x=2473.5,
        spawn_y=-1658.8,
        spawn_z=12.2,
        spawn_heading=90.0,
        waypoints=(
            (2473.5, -1658.8), (2460.5, -1658.8), (2454.4, -1658.9), (2447.1, -1658.8),
            (2432.0, -1658.8), (2425.2, -1658.8), (2414.2, -1658.9), (2407.5, -1659.0),
            (2390.2, -1658.9), (2385.8, -1658.9), (2375.9, -1658.9), (2371.4, -1658.9),
            (2365.6, -1658.9), (2353.6, -1658.8), (2342.6, -1658.9), (2330.1, -1658.9),
            (2323.2, -1658.9), (2304.8, -1658.8), (2286.0, -1658.9), (2271.5, -1658.9),
            (2257.2, -1658.9), (2248.9, -1656.8), (2240.0, -1654.2), (2230.0, -1651.6),
        ),
        description="Grove Street westbound, two-way residential road with a gentle bend (~244 m).",
    ),
    Scenario(
        id=1,
        name="commerce_avenue",
        spawn_x=1499.5,
        spawn_y=-1592.1,
        spawn_z=12.4,
        spawn_heading=90.0,
        waypoints=(
            (1499.5, -1592.1), (1479.5, -1592.1), (1459.5, -1592.1), (1439.5, -1592.1),
            (1429.4, -1592.1), (1419.5, -1592.1), (1406.0, -1592.2), (1399.6, -1591.6),
            (1372.0, -1584.9), (1358.5, -1581.0), (1344.1, -1577.0), (1331.6, -1573.8),
            (1327.0, -1572.5), (1312.4, -1572.0),
        ),
        description="Commerce westbound, near-straight two-way urban road (~190 m).",
    ),
    Scenario(
        id=2,
        name="east_beach_freeway",
        spawn_x=2212.4,
        spawn_y=-1384.2,
        spawn_z=22.8,
        spawn_heading=90.0,
        waypoints=(
            (2212.4, -1384.2), (2182.4, -1384.2), (2166.8, -1384.2), (2142.4, -1384.2),
            (2130.8, -1384.1), (2112.4, -1384.2), (2098.2, -1384.1), (2081.6, -1384.2),
            (2075.2, -1383.5), (2072.1, -1381.2), (2070.0, -1378.1), (2069.2, -1374.2),
            (2069.2, -1368.0), (2069.2, -1358.4), (2069.2, -1340.8), (2069.2, -1330.8),
            (2069.2, -1320.2), (2069.4, -1300.8), (2069.2, -1289.2), (2069.2, -1279.6),
        ),
        description=("East Beach two-way road with a 90-degree right bend (~243 m). "
                     "Name kept for checkpoint/log continuity; it is not the freeway."),
    ),
    # ── Held-out evaluation routes (ids 3+): never in the training rotation ──
    Scenario(
        id=3,
        name="heldout_straight_ns",
        spawn_x=369.6,
        spawn_y=-1662.9,
        spawn_z=31.6,
        spawn_heading=180.2,
        waypoints=((369.6, -1662.9), (369.7, -1672.9), (369.8, -1682.9), (369.8, -1692.9), (369.8, -1702.9), (369.8, -1712.9), (369.7, -1722.9), (369.8, -1732.9), (369.8, -1742.9), (369.8, -1752.9), (369.8, -1762.9), (369.8, -1772.9), (369.6, -1782.9), (369.6, -1792.9), (369.8, -1802.9), (369.8, -1812.9), (369.8, -1822.9), (369.8, -1832.9), (369.8, -1842.9), (369.8, -1852.9), (369.6, -1862.9), (369.6, -1872.9), (369.8, -1882.9), (369.8, -1892.9)),
        description="HELD-OUT evaluation route (generated from NODES*.DAT, never trained on): "
                    "two-way 1+1 road, 9 deg of turning over ~230 m.",
    ),
    Scenario(
        id=4,
        name="heldout_straight_ew",
        spawn_x=2521.5,
        spawn_y=-1047.6,
        spawn_z=68.2,
        spawn_heading=270.0,
        waypoints=((2521.5, -1047.6), (2531.5, -1047.6), (2541.5, -1047.6), (2551.5, -1047.6), (2561.5, -1047.6), (2571.5, -1047.6), (2581.5, -1047.6), (2591.5, -1047.8), (2601.5, -1047.8), (2611.5, -1047.8), (2621.5, -1047.6), (2631.5, -1047.8), (2641.5, -1047.7), (2651.5, -1047.8), (2661.5, -1047.6), (2671.5, -1047.6), (2681.5, -1047.6), (2691.5, -1047.6), (2701.5, -1047.6), (2711.5, -1047.6), (2721.5, -1047.6), (2731.5, -1047.6), (2741.5, -1047.6), (2751.5, -1047.9)),
        description="HELD-OUT evaluation route (generated from NODES*.DAT, never trained on): "
                    "two-way 1+1 road, 11 deg of turning over ~230 m.",
    ),
    Scenario(
        id=5,
        name="heldout_bends",
        spawn_x=1863.9,
        spawn_y=-1015.0,
        spawn_z=35.0,
        spawn_heading=260.9,
        waypoints=((1863.9, -1015.0), (1873.7, -1016.6), (1883.6, -1018.1), (1893.5, -1019.7), (1903.4, -1021.0), (1913.3, -1022.2), (1923.3, -1023.4), (1933.2, -1024.7), (1943.1, -1025.5), (1953.1, -1026.2), (1963.1, -1026.2), (1973.1, -1026.5), (1983.1, -1026.6), (1993.1, -1026.9), (2003.1, -1027.4), (2013.1, -1028.2), (2023.0, -1029.3), (2032.9, -1030.7), (2042.7, -1032.8), (2052.5, -1035.0), (2062.0, -1038.1), (2071.1, -1042.5), (2079.7, -1047.6), (2087.9, -1053.2)),
        description="HELD-OUT evaluation route (generated from NODES*.DAT, never trained on): "
                    "two-way 1+1 road, 48 deg of turning over ~230 m.",
    ),
    Scenario(
        id=6,
        name="heldout_corner",
        spawn_x=2484.5,
        spawn_y=-2572.2,
        spawn_z=12.4,
        spawn_heading=180.0,
        waypoints=((2484.5, -2572.2), (2484.5, -2582.2), (2484.5, -2592.2), (2484.5, -2602.2), (2484.6, -2612.2), (2484.6, -2622.2), (2484.6, -2632.2), (2484.6, -2642.2), (2482.3, -2651.8), (2475.7, -2659.2), (2466.7, -2662.8), (2456.7, -2663.2), (2446.7, -2663.3), (2436.7, -2663.2), (2426.7, -2663.2), (2416.7, -2663.2), (2406.7, -2663.2), (2396.7, -2662.9), (2386.7, -2662.7), (2376.7, -2663.0), (2366.7, -2663.2), (2356.7, -2663.2), (2346.7, -2663.2), (2336.7, -2663.2)),
        description="HELD-OUT evaluation route (generated from NODES*.DAT, never trained on): "
                    "two-way 1+1 road, 100 deg of turning over ~229 m.",
    ),
    # ── More training routes (generated, >=300 m from every held-out route) ──
    Scenario(
        id=7, name="train_straight_1", spawn_x=1058.4, spawn_y=-1154.8, spawn_z=22.6, spawn_heading=180.0,
        waypoints=((1058.4, -1154.8), (1058.4, -1164.8), (1058.5, -1174.8), (1058.5, -1184.8), (1058.3, -1194.7), (1058.4, -1204.7), (1058.5, -1214.7), (1058.5, -1224.7), (1058.5, -1234.7), (1058.5, -1244.7), (1058.5, -1254.7), (1058.5, -1264.7), (1058.5, -1274.7), (1058.5, -1284.7), (1058.5, -1294.7), (1058.2, -1304.7), (1058.2, -1314.7), (1058.2, -1324.7), (1058.2, -1334.7), (1058.2, -1344.7), (1058.5, -1354.7), (1058.5, -1364.7), (1058.3, -1374.7), (1058.2, -1384.7)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 14 deg of turning over ~230 m.",
    ),
    Scenario(
        id=8, name="train_straight_2", spawn_x=2687.1, spawn_y=-1932.1, spawn_z=12.4, spawn_heading=90.0,
        waypoints=((2687.1, -1932.1), (2677.1, -1932.1), (2667.1, -1932.2), (2657.1, -1932.2), (2647.1, -1932.2), (2637.1, -1932.2), (2627.1, -1932.0), (2617.1, -1931.9), (2607.1, -1932.0), (2597.1, -1932.1), (2587.1, -1932.1), (2577.1, -1932.0), (2567.1, -1931.9), (2557.1, -1932.2), (2547.1, -1932.3), (2537.1, -1932.2), (2527.1, -1932.2), (2517.1, -1932.2), (2507.1, -1932.2), (2497.1, -1932.2), (2487.1, -1932.2), (2477.1, -1932.2), (2467.1, -1932.2), (2457.1, -1932.2)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 12 deg of turning over ~230 m.",
    ),
    Scenario(
        id=9, name="train_straight_3", spawn_x=2112.6, spawn_y=-1676.4, spawn_z=13.5, spawn_heading=356.0,
        waypoints=((2112.6, -1676.4), (2113.3, -1666.4), (2112.5, -1656.3), (2112.5, -1646.3), (2112.5, -1636.3), (2112.5, -1626.3), (2112.5, -1616.3), (2112.5, -1606.3), (2112.5, -1596.3), (2112.5, -1586.3), (2112.5, -1576.3), (2112.5, -1566.3), (2112.5, -1556.3), (2112.5, -1546.3), (2112.5, -1536.3), (2112.5, -1526.3), (2112.5, -1516.3), (2112.5, -1506.3), (2112.5, -1496.3), (2112.6, -1486.3), (2112.6, -1476.3), (2112.6, -1466.3), (2112.4, -1456.3), (2112.3, -1446.3)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 17 deg of turning over ~230 m.",
    ),
    Scenario(
        id=10, name="train_straight_4", spawn_x=1346.0, spawn_y=-1280.8, spawn_z=12.4, spawn_heading=90.0,
        waypoints=((1346.0, -1280.8), (1336.0, -1280.8), (1326.0, -1280.8), (1316.0, -1280.6), (1306.0, -1280.6), (1296.0, -1280.6), (1286.0, -1280.6), (1276.0, -1281.0), (1266.0, -1280.9), (1256.0, -1280.5), (1246.0, -1280.5), (1236.0, -1280.6), (1226.0, -1280.8), (1216.0, -1280.8), (1206.0, -1280.8), (1196.0, -1280.8), (1186.0, -1280.8), (1176.0, -1280.8), (1166.0, -1280.8), (1156.0, -1280.6), (1146.0, -1280.6), (1136.0, -1280.6), (1126.0, -1280.6), (1116.0, -1280.6)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 12 deg of turning over ~230 m.",
    ),
    Scenario(
        id=11, name="train_bends_1", spawn_x=603.4, spawn_y=-1162.5, spawn_z=44.8, spawn_heading=131.3,
        waypoints=((603.4, -1162.5), (595.9, -1169.1), (587.4, -1174.4), (578.7, -1179.1), (569.6, -1183.3), (560.3, -1187.1), (551.0, -1190.7), (541.6, -1194.1), (532.2, -1197.6), (522.9, -1201.3), (513.8, -1205.3), (504.4, -1208.7), (494.9, -1211.9), (485.5, -1215.2), (476.1, -1218.6), (466.6, -1222.0), (457.3, -1225.5), (447.9, -1228.8), (438.5, -1232.3), (429.2, -1235.9), (419.8, -1239.5), (410.5, -1243.2), (401.3, -1247.1), (392.1, -1250.9)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 43 deg of turning over ~230 m.",
    ),
    Scenario(
        id=12, name="train_bends_2", spawn_x=807.4, spawn_y=-1323.1, spawn_z=12.1, spawn_heading=265.4,
        waypoints=((807.4, -1323.1), (817.3, -1323.9), (827.3, -1324.7), (837.4, -1324.0), (847.4, -1324.0), (857.4, -1324.0), (867.4, -1324.0), (877.4, -1324.0), (887.4, -1324.0), (897.4, -1324.0), (907.4, -1324.1), (917.4, -1324.2), (927.4, -1324.2), (937.4, -1324.3), (947.4, -1324.1), (957.4, -1324.1), (967.4, -1324.2), (977.4, -1324.2), (987.4, -1324.2), (997.4, -1324.2), (1007.4, -1324.2), (1017.4, -1324.2), (1027.4, -1324.2), (1037.4, -1324.2)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 20 deg of turning over ~230 m.",
    ),
    Scenario(
        id=13, name="train_bends_3", spawn_x=2310.0, spawn_y=-2056.8, spawn_z=12.4, spawn_heading=124.8,
        waypoints=((2310.0, -2056.8), (2301.8, -2062.4), (2294.6, -2069.4), (2287.5, -2076.5), (2280.5, -2083.6), (2273.2, -2090.4), (2266.1, -2097.5), (2259.1, -2104.6), (2252.1, -2111.8), (2245.1, -2118.8), (2238.0, -2126.0), (2231.0, -2133.0), (2223.8, -2140.0), (2216.7, -2147.0), (2209.8, -2154.3), (2202.7, -2161.3), (2195.6, -2168.3), (2188.5, -2175.4), (2181.4, -2182.5), (2174.3, -2189.5), (2167.2, -2196.5), (2160.2, -2203.7), (2153.1, -2210.7), (2146.1, -2217.8)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 30 deg of turning over ~230 m.",
    ),
    Scenario(
        id=14, name="train_bends_4", spawn_x=1691.9, spawn_y=-2625.8, spawn_z=12.5, spawn_heading=267.7,
        waypoints=((1691.9, -2625.8), (1701.9, -2626.2), (1711.9, -2626.4), (1721.9, -2626.7), (1731.8, -2627.6), (1741.8, -2629.1), (1751.8, -2629.0), (1761.8, -2628.9), (1771.8, -2627.7), (1781.8, -2627.6), (1791.8, -2627.4), (1801.8, -2627.2), (1811.8, -2627.1), (1821.7, -2628.5), (1831.6, -2630.0), (1841.5, -2629.9), (1851.5, -2629.8), (1861.5, -2629.7), (1871.5, -2629.6), (1881.5, -2629.5), (1891.5, -2629.5), (1901.5, -2629.5), (1911.5, -2629.8), (1921.5, -2630.1)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 52 deg of turning over ~230 m.",
    ),
    Scenario(
        id=15, name="train_corner_1", spawn_x=1913.0, spawn_y=-1340.8, spawn_z=12.4, spawn_heading=90.0,
        waypoints=((1913.0, -1340.8), (1903.0, -1340.8), (1893.0, -1340.9), (1883.0, -1340.9), (1873.0, -1340.9), (1863.0, -1340.9), (1853.0, -1340.9), (1849.2, -1342.4), (1849.2, -1343.4), (1849.2, -1347.1), (1849.1, -1357.1), (1849.1, -1367.1), (1849.1, -1377.1), (1849.1, -1387.1), (1849.1, -1397.1), (1849.1, -1407.1), (1849.1, -1417.1), (1849.1, -1427.1), (1849.1, -1437.1), (1849.2, -1447.1), (1849.2, -1457.1), (1849.2, -1467.1), (1849.2, -1477.1), (1848.9, -1487.1), (1848.4, -1497.1), (1846.4, -1506.8)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 104 deg of turning over ~230 m.",
    ),
    Scenario(
        id=16, name="train_corner_2", spawn_x=289.4, spawn_y=-1250.2, spawn_z=72.9, spawn_heading=254.9,
        waypoints=((289.4, -1250.2), (298.9, -1252.8), (308.8, -1252.9), (318.6, -1250.9), (328.1, -1247.9), (337.4, -1244.2), (346.6, -1240.3), (355.6, -1235.9), (364.5, -1231.4), (373.2, -1226.4), (382.2, -1222.0), (391.2, -1217.5), (400.8, -1214.7), (410.8, -1213.3), (420.8, -1213.3), (430.7, -1214.8), (440.3, -1217.3), (449.7, -1220.7), (458.7, -1225.1), (467.2, -1230.3), (475.4, -1236.0), (483.2, -1242.4), (490.4, -1249.3), (497.3, -1256.5)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 131 deg of turning over ~230 m.",
    ),
    Scenario(
        id=17, name="train_corner_3", spawn_x=1826.2, spawn_y=-1932.1, spawn_z=12.2, spawn_heading=269.4,
        waypoints=((1826.2, -1932.1), (1836.2, -1932.2), (1846.2, -1932.2), (1856.2, -1932.2), (1866.2, -1932.2), (1876.2, -1932.2), (1886.2, -1932.2), (1896.2, -1932.2), (1906.2, -1932.2), (1916.2, -1932.2), (1926.2, -1932.2), (1936.2, -1932.2), (1946.2, -1932.2), (1956.2, -1932.2), (1966.2, -1932.2), (1976.2, -1932.2), (1986.2, -1932.2), (1996.2, -1932.2), (2006.2, -1932.2), (2016.2, -1932.0), (2026.2, -1932.0), (2036.2, -1932.0), (2046.2, -1932.0)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 93 deg of turning over ~230 m.",
    ),
    Scenario(
        id=18, name="train_corner_4", spawn_x=2081.2, spawn_y=-1928.1, spawn_z=12.2, spawn_heading=117.8,
        waypoints=((2081.2, -1928.1), (2079.2, -1931.3), (2073.4, -1932.2), (2063.4, -1932.2), (2053.4, -1932.1), (2043.4, -1932.0), (2033.4, -1932.0), (2023.4, -1931.9), (2013.4, -1932.0), (2003.4, -1932.2), (1993.4, -1932.2), (1983.4, -1932.2), (1973.4, -1932.2), (1963.4, -1932.2), (1953.4, -1932.2), (1943.4, -1932.2), (1933.4, -1932.2), (1923.4, -1932.2), (1913.4, -1932.2), (1903.4, -1932.2), (1893.4, -1932.2), (1883.4, -1932.2), (1873.4, -1932.2), (1863.4, -1932.2), (1853.4, -1932.2)),
        description="Generated training route (NODES*.DAT, 1+1 two-way), 87 deg of turning over ~230 m.",
    ),
)


# The env's training rotation; the routes after these are held out for evaluation.
TRAINING_SCENARIO_IDS: tuple[int, ...] = (0, 1, 2) + tuple(range(7, 19))
HELDOUT_SCENARIO_IDS: tuple[int, ...] = tuple(sc.id for sc in SCENARIOS if sc.id not in TRAINING_SCENARIO_IDS)


def get_scenario(key: int | str) -> Scenario:
    """Look up a scenario by integer ID or string name."""
    if isinstance(key, int):
        if 0 <= key < len(SCENARIOS):
            return SCENARIOS[key]
        raise KeyError(f"Scenario index {key} out of range [0, {len(SCENARIOS) - 1}]")
    if isinstance(key, str):
        for sc in SCENARIOS:
            if sc.name.lower() == key.lower():
                return sc
        raise KeyError(f"Unknown scenario name: '{key}'")
    raise TypeError(f"Scenario key must be int or str, got {type(key)}")


def list_scenarios() -> list[Scenario]:
    """Return all defined scenarios."""
    return list(SCENARIOS)

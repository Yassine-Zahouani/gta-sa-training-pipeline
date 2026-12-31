"""Parser for the game-side perception channel (camera, rays, detected entities).

The perception companion script (``bridge/gtasa_perception.js``) emits one JSON line
per sensor tick on its own channel::

    HH:MM:SS [INFO] ["gtasa_p"] "GTA_SA_PERCEPT {...}"

This module validates those lines into :class:`PerceptionFrame` objects. It is kept
deliberately separate from :mod:`src.gta_sa.protocol` for two reasons:

* The telemetry schema is strict and versioned; perception frames are a different
  contract at a different rate, so folding them in would force a version bump and
  invalidate every dataset recorded so far for no benefit.
* The channel name contains neither ``GTA_SA_BRIDGE`` nor ``GTA_SA_DIAG``, so the
  telemetry reader silently ignores perception lines and vice versa. That separation
  is asserted by tests rather than assumed.

Nothing here launches, attaches to, or modifies the game.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Optional

from .protocol import MAX_MESSAGE_BYTES, ProtocolError
from .schema import RAY_BLOCKED, RAY_CLEAR, RAY_FAILED, VALID_RAY_VALUES

PERCEPT_PREFIX = "GTA_SA_PERCEPT "
PERCEPT_MARKER = "GTA_SA_PERCEPT"
# The telemetry channel, checked so a mis-labelled line cannot be claimed by both.
BRIDGE_MARKER = "GTA_SA_BRIDGE"
DIAG_PREFIX = "GTA_SA_DIAG "

# Valid ray semantics: 0.0=blocked, 1.0=clear, 0.5=sensor failure / unknown.
# 0.5 ("failed") must never be confused with 0.0 ("blocked"): treating a broken sensor
# as an obstacle would fabricate data the policy then learns to avoid.
_VALID_RAY_VALUES = VALID_RAY_VALUES


@dataclass(frozen=True)
class DetectedEntity:
    """One nearby object, expressed in the vehicle's own frame."""

    range: float
    front: float
    left: float
    speed: float = 0.0
    model: int = -1

    def __post_init__(self) -> None:
        _bounded_finite(self.range, "range", 0.0, 10000.0)
        _bounded_finite(self.front, "front", -10000.0, 10000.0)
        _bounded_finite(self.left, "left", -10000.0, 10000.0)
        _bounded_finite(self.speed, "speed", 0.0, 500.0)


@dataclass(frozen=True)
class VehiclePosition:
    """World position of the sensor origin, from the game's own coordinates.

    Needed by the offline road graph (``src/gta_sa/road_graph.py``), which
    cannot place the car on the node graph without a world position. Units are
    the same GTA world metres the node files use.
    """

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        _bounded_finite(self.x, "position.x", -100000.0, 100000.0)
        _bounded_finite(self.y, "position.y", -100000.0, 100000.0)
        _bounded_finite(self.z, "position.z", -100000.0, 100000.0)


@dataclass(frozen=True)
class RoadFrame:
    """Lane position from the game's own road-node geometry (03D3).

    ``left`` is the lateral offset of the vehicle relative to the node's heading,
    positive on the LEFT of the road direction. Right-hand traffic means the
    right lane sits at negative ``left``; a large positive ``left`` (or a large
    ``dir_err_deg``) reads as the wrong lane / wrong way. Raw node fields are
    carried so the sign convention stays checkable from data.
    """

    node_x: float
    node_y: float
    node_angle_rad: float
    front: float
    left: float
    dir_err_deg: float

    def __post_init__(self) -> None:
        for name in ("node_x", "node_y", "front", "left"):
            _bounded_finite(getattr(self, name), name, -100000.0, 100000.0)
        _bounded_finite(self.node_angle_rad, "node_angle_rad", -10.0, 10.0)
        _bounded_finite(self.dir_err_deg, "dir_err_deg", -360.0, 360.0)


@dataclass(frozen=True)
class CarHealth:
    """Vehicle health plus a per-tick damage flag (any impact of any kind)."""

    health: int
    damaged: bool

    def __post_init__(self) -> None:
        if isinstance(self.health, bool) or not isinstance(self.health, int):
            raise ProtocolError("car_health.health must be an integer")
        if self.health < 0 or self.health > 100000:
            raise ProtocolError(f"car_health.health {self.health} outside [0, 100000]")
        if not isinstance(self.damaged, bool):
            raise ProtocolError("car_health.damaged must be a boolean")


@dataclass(frozen=True)
class TrafficLights:
    """The game's two global signal-group phases, or explicitly unavailable.

    Field names are historical: ``ns`` is signal group 1 and ``we`` signal group 2.
    Which group a road link obeys is stored per link in its navi record (see
    :class:`src.gta_sa.road_graph.NaviMap`), not decided by the road's axis.
    """

    available: bool
    ns: Optional[int] = None  # group 1: 0 green, 1 amber, 2 red
    we: Optional[int] = None  # group 2

    def __post_init__(self) -> None:
        if not isinstance(self.available, bool):
            raise ProtocolError("traffic_lights.available must be a boolean")
        if self.available:
            if self.ns not in (0, 1, 2) or self.we not in (0, 1, 2):
                raise ProtocolError("available traffic phases must be 0=green, 1=yellow, 2=red")
        elif self.ns is not None or self.we is not None:
            raise ProtocolError("unavailable traffic phases must both be null")


@dataclass(frozen=True)
class VehicleControls:
    """Controls applied to the vehicle this tick, by the player or the game's AI.

    ``steer`` is the steering angle in radians (positive/negative as the game
    stores it), ``gas`` −1…1 (negative reverses), ``brake`` 0…1.
    """

    steer: float
    gas: float
    brake: float
    handbrake: bool

    def __post_init__(self) -> None:
        _bounded_finite(self.steer, "controls.steer", -10.0, 10.0)
        _bounded_finite(self.gas, "controls.gas", -2.0, 2.0)
        _bounded_finite(self.brake, "controls.brake", -2.0, 2.0)
        if not isinstance(self.handbrake, bool):
            raise ProtocolError("controls.handbrake must be a boolean")


@dataclass(frozen=True)
class PerceptionFrame:
    """One sensor tick from the in-game perception script.

    ``position`` defaults to ``None`` so recorders written against the older
    schema (no world position) keep constructing frames; presence of an actual
    position is what the v3 merge uses.
    """

    sequence: int
    tick: int
    camera: str
    forward: tuple[float, float]
    position: Optional[VehiclePosition] = None
    ray_angles_deg: tuple[float, ...] = ()
    ray_ranges: tuple[float, ...] = ()
    rays: tuple[tuple[float, ...], ...] = ()
    # Where each ray first hits, as a fraction of its range (1 = clear, -1 = failed);
    # same layout as ``rays``. Empty from scripts older than 2026-12-18.
    ray_dist: tuple[tuple[float, ...], ...] = ()
    nearest_car: Optional[DetectedEntity] = None
    nearest_ped: Optional[DetectedEntity] = None
    photo: bool = False
    image_source: str = "none"
    road: Optional[RoadFrame] = None
    car_health: Optional[CarHealth] = None
    traffic_lights: TrafficLights = field(default_factory=lambda: TrafficLights(False))
    timestamp_ms: Optional[float] = None
    controls: Optional[VehicleControls] = None
    # Surface id under each of the 4 wheels (data\surfinfo.dat order), -1 = airborne.
    wheel_surfaces: Optional[tuple[int, ...]] = None
    # Vehicle speed in metres per second of game time (Car.getSpeed, 02E3).
    speed: Optional[float] = None
    # Top-level JSON keys that are not part of the known schema are carried here
    # so future script extensions survive parsing instead of raising TypeError.
    extra: dict = field(default_factory=dict)


def _bounded_finite(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ProtocolError(f"{name} must be finite, got {value!r}")
    if result < low or result > high:
        raise ProtocolError(f"{name}={result} outside [{low}, {high}]")
    return result


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ProtocolError(f"{name} must be non-negative, got {value!r}")
    return value


def _parse_entity(payload: object, name: str) -> Optional[DetectedEntity]:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ProtocolError(f"{name} must be an object or null, got {payload!r}")
    known = {"range", "front", "left", "speed", "model"}
    unknown = set(payload) - known
    if unknown:
        raise ProtocolError(f"{name} has unexpected keys: {sorted(unknown)}")
    if "range" not in payload:
        raise ProtocolError(f"{name} is missing 'range'")
    return DetectedEntity(
        range=_bounded_finite(payload["range"], f"{name}.range", 0.0, 10000.0),
        front=_bounded_finite(payload.get("front", 0.0), f"{name}.front", -10000.0, 10000.0),
        left=_bounded_finite(payload.get("left", 0.0), f"{name}.left", -10000.0, 10000.0),
        speed=_bounded_finite(payload.get("speed", 0.0), f"{name}.speed", 0.0, 500.0),
        model=int(payload.get("model", -1)),
    )


def _parse_road(payload: object) -> Optional[RoadFrame]:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ProtocolError(f"road must be an object or null, got {payload!r}")
    required = {"node_x", "node_y", "node_angle_rad", "front", "left", "dir_err_deg"}
    if set(payload) != required:
        raise ProtocolError(f"road keys mismatch: {sorted(payload)} (expected {sorted(required)})")
    return RoadFrame(
        node_x=_bounded_finite(payload["node_x"], "road.node_x", -100000.0, 100000.0),
        node_y=_bounded_finite(payload["node_y"], "road.node_y", -100000.0, 100000.0),
        node_angle_rad=_bounded_finite(payload["node_angle_rad"], "road.node_angle_rad", -10.0, 10.0),
        front=_bounded_finite(payload["front"], "road.front", -100000.0, 100000.0),
        left=_bounded_finite(payload["left"], "road.left", -100000.0, 100000.0),
        dir_err_deg=_bounded_finite(payload["dir_err_deg"], "road.dir_err_deg", -360.0, 360.0),
    )


def _parse_position(payload: object) -> Optional[VehiclePosition]:
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) != {"x", "y", "z"}:
        raise ProtocolError("position must be an object with exactly x, y, z")
    return VehiclePosition(
        _bounded_finite(payload["x"], "position.x", -100000.0, 100000.0),
        _bounded_finite(payload["y"], "position.y", -100000.0, 100000.0),
        _bounded_finite(payload["z"], "position.z", -100000.0, 100000.0),
    )


def _parse_traffic_lights(payload: object) -> TrafficLights:
    if payload is None:
        return TrafficLights(False)
    if not isinstance(payload, dict) or set(payload) != {"available", "ns", "we"}:
        raise ProtocolError("traffic_lights must contain exactly available, ns, we")
    available = payload["available"]
    if not isinstance(available, bool):
        raise ProtocolError("traffic_lights.available must be a boolean")
    if not available:
        if payload["ns"] is not None or payload["we"] is not None:
            raise ProtocolError("unavailable traffic phases must be null")
        return TrafficLights(False)
    phases = (payload["ns"], payload["we"])
    if any(isinstance(v, bool) or not isinstance(v, int) for v in phases):
        raise ProtocolError("available traffic phases must be integer enums")
    return TrafficLights(True, phases[0], phases[1])


def _parse_controls(payload: object) -> Optional[VehicleControls]:
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) != {"steer", "gas", "brake", "handbrake"}:
        raise ProtocolError("controls must contain exactly steer, gas, brake, handbrake")
    return VehicleControls(
        steer=_bounded_finite(payload["steer"], "controls.steer", -10.0, 10.0),
        gas=_bounded_finite(payload["gas"], "controls.gas", -2.0, 2.0),
        brake=_bounded_finite(payload["brake"], "controls.brake", -2.0, 2.0),
        handbrake=payload["handbrake"],
    )


def _parse_wheel_surfaces(payload: object) -> Optional[tuple[int, ...]]:
    if payload is None:
        return None
    if not isinstance(payload, (list, tuple)) or len(payload) != 4:
        raise ProtocolError("wheel_surfaces must be a list of 4 integers")
    out = []
    for i, value in enumerate(payload):
        if isinstance(value, bool) or not isinstance(value, int) or not -1 <= value <= 255:
            raise ProtocolError(f"wheel_surfaces[{i}] must be -1..255, got {value!r}")
        out.append(value)
    return tuple(out)


def _parse_car_health(payload: object) -> Optional[CarHealth]:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ProtocolError(f"car_health must be an object or null, got {payload!r}")
    if set(payload) != {"health", "damaged"}:
        raise ProtocolError(f"car_health keys mismatch: {sorted(payload)}")
    health = payload["health"]
    if isinstance(health, bool) or not isinstance(health, (int, float)):
        raise ProtocolError("car_health.health must be a number")
    damaged = payload["damaged"]
    if not isinstance(damaged, bool):
        raise ProtocolError("car_health.damaged must be a boolean")
    return CarHealth(health=int(health), damaged=damaged)


def frame_from_json(payload_text: str) -> PerceptionFrame:
    """Parse and strictly validate one perception payload."""
    try:
        data = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise ProtocolError(f"perception payload is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ProtocolError("perception payload must be a JSON object")

    if data.get("version") != 1:
        raise ProtocolError(f"unsupported perception version {data.get('version')!r}")
    sequence = _positive_int(data.get("sequence"), "sequence")
    tick = _positive_int(data.get("tick"), "tick")

    camera = data.get("camera")
    if not isinstance(camera, str) or not camera:
        raise ProtocolError(f"camera must be a non-empty string, got {camera!r}")

    forward = data.get("forward")
    if (not isinstance(forward, (list, tuple)) or len(forward) != 2):
        raise ProtocolError(f"forward must be a 2-vector, got {forward!r}")
    forward_pair = (
        _bounded_finite(forward[0], "forward[0]", -10.0, 10.0),
        _bounded_finite(forward[1], "forward[1]", -10.0, 10.0),
    )
    # A forward vector must point somewhere; a zero vector means the API did not
    # supply one and any bearing derived from it would be meaningless.
    if forward_pair[0] == 0.0 and forward_pair[1] == 0.0 and camera == "first-person":
        raise ProtocolError("forward vector is zero while the camera is first-person")

    angles = data.get("ray_angles_deg")
    ranges = data.get("ray_ranges")
    rays = data.get("rays")
    if not isinstance(angles, (list, tuple)) or not angles:
        raise ProtocolError("ray_angles_deg must be a non-empty list")
    if not isinstance(ranges, (list, tuple)) or not ranges:
        raise ProtocolError("ray_ranges must be a non-empty list")
    if not isinstance(rays, (list, tuple)) or len(rays) != len(angles):
        raise ProtocolError(
            f"rays must have one row per angle ({len(angles)}), got {len(rays) if isinstance(rays, (list, tuple)) else 'n/a'}"
        )

    angle_values = tuple(
        _bounded_finite(a, f"ray_angles_deg[{i}]", -360.0, 360.0)
        for i, a in enumerate(angles)
    )
    range_values = tuple(
        _bounded_finite(r, f"ray_ranges[{i}]", 0.0, 1000.0) for i, r in enumerate(ranges)
    )
    rows = []
    for i, row in enumerate(rays):
        if not isinstance(row, (list, tuple)) or len(row) != len(range_values):
            raise ProtocolError(
                f"rays[{i}] must have {len(range_values)} values, got {row!r}"
            )
        clean = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProtocolError(f"rays[{i}][{j}] must be a number, got {value!r}")
            value = float(value)
            if value not in _VALID_RAY_VALUES:
                raise ProtocolError(
                    f"rays[{i}][{j}]={value} is not one of "
                    f"{sorted(_VALID_RAY_VALUES)} (0.0=blocked, 1.0=clear, 0.5=failed)"
                )
            clean.append(value)
        rows.append(tuple(clean))

    photo = data.get("photo")
    if not isinstance(photo, bool):
        raise ProtocolError(f"photo must be a boolean, got {photo!r}")
    image_source = data.get("image_source", "none")
    if image_source not in ("none", "external_desktop"):
        raise ProtocolError("image_source must be 'none' or 'external_desktop'")
    if photo and image_source != "none":
        raise ProtocolError("in-game photo and external image source cannot coexist")

    raw_ts = data.get("timestamp_ms")
    timestamp_ms = None
    if raw_ts is not None:
        timestamp_ms = _bounded_finite(raw_ts, "timestamp_ms", 0.0, 1e16)

    known = {
        "version", "sequence", "tick", "timestamp_ms", "in_vehicle", "camera", "forward", "position",
        "ray_angles_deg", "ray_ranges", "rays", "nearest_car", "nearest_ped", "photo",
        "road", "car_health", "traffic_lights", "image_source", "controls", "wheel_surfaces",
        "speed", "ray_dist",
    }
    extra = {k: v for k, v in data.items() if k not in known}

    return PerceptionFrame(
        sequence=sequence,
        tick=tick,
        camera=camera,
        forward=forward_pair,
        ray_angles_deg=angle_values,
        ray_ranges=range_values,
        rays=tuple(rows),
        ray_dist=_parse_ray_dist(data.get("ray_dist"), len(rows), len(range_values)),
        nearest_car=_parse_entity(data.get("nearest_car"), "nearest_car"),
        nearest_ped=_parse_entity(data.get("nearest_ped"), "nearest_ped"),
        position=_parse_position(data.get("position")),
        photo=photo,
        image_source=image_source,
        road=_parse_road(data.get("road")),
        car_health=_parse_car_health(data.get("car_health")),
        traffic_lights=_parse_traffic_lights(data.get("traffic_lights")),
        timestamp_ms=timestamp_ms,
        controls=_parse_controls(data.get("controls")),
        wheel_surfaces=_parse_wheel_surfaces(data.get("wheel_surfaces")),
        speed=(None if data.get("speed") is None
               else _bounded_finite(data["speed"], "speed", 0.0, 200.0)),
        extra=extra,
    )


def _parse_ray_dist(value: object, n_angles: int, n_ranges: int) -> tuple[tuple[float, ...], ...]:
    """Ray hit fractions (2026-12-18); () when absent or malformed (the binary rays still work)."""
    if not isinstance(value, (list, tuple)) or len(value) != n_angles:
        return ()
    rows = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != n_ranges:
            return ()
        clean = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (-1.0 <= float(v) <= 1.0):
                return ()
            clean.append(float(v))
        rows.append(tuple(clean))
    return tuple(rows)


def parse_percept_line(line: str) -> Optional[PerceptionFrame]:
    """Return the PerceptionFrame in a log line, or None for unrelated log lines.

    Perception lines never raise :class:`BridgeScriptError` and are not related to
    telemetry records; a line that is neither is simply ignored so third-party log
    noise (CLEO and other mods share this file) does not abort a read.
    """
    if not isinstance(line, str):
        raise ProtocolError("log line must be text")
    index = line.find(PERCEPT_PREFIX)
    if index < 0:
        return None
    payload = _unwrap(line[index + len(PERCEPT_PREFIX):]).strip()
    if not payload:
        raise ProtocolError("perception line has no payload")
    return frame_from_json(payload)


def _unwrap(text: str) -> str:
    """Undo the quoting CLEO Redux applies to log() output.

    Redux writes a message as a quoted JSON string literal with inner quotes escaped,
    so text after the prefix may arrive as ``{"version":1...}`` with a trailing quote.
    See :mod:`src.gta_sa.bridge` for the same treatment on the telemetry channel.
    """
    candidate = text.rstrip()
    if not candidate:
        return text
    backslash_quote = chr(92) + chr(34)
    quote = chr(34)
    if backslash_quote in candidate:
        trimmed = candidate[:-1] if candidate.endswith(quote) else candidate
        try:
            decoded = json.loads(quote + trimmed + quote)
        except json.JSONDecodeError:
            return text
        return decoded if isinstance(decoded, str) else text
    if candidate.endswith(quote) and candidate.count(quote) == 1:
        return candidate[:-1]
    return text


def iter_perceptions(path: str | Path):
    """Yield every complete perception frame in a log file."""
    from .bridge import extract_diag  # local import: bridge holds the shared unwrap

    log_path = Path(path)
    if not log_path.is_file():
        return
    with log_path.open("r", encoding="utf-8", errors="replace") as stream:
        pending = ""
        for raw_line in stream:
            pending += raw_line
            if not pending.endswith("\n"):
                if len(pending) > MAX_MESSAGE_BYTES:
                    pending = ""
                continue
            line, pending = pending, ""
            # Telemetry and diagnostics belong to other channels; skipping them here
            # keeps the two parsers independent.
            if line.find(BRIDGE_MARKER) >= 0 or extract_diag(line) is not None:
                continue
            frame = parse_percept_line(line.rstrip("\n"))
            if frame is not None:
                yield frame


def read_perceptions(path: str | Path) -> list[PerceptionFrame]:
    """Read every perception frame currently in a log file."""
    return list(iter_perceptions(path))


def open_shared(path: str | Path) -> BinaryIO:
    """Open a file for reading without stopping its writer from replacing or deleting it."""
    if os.name != "nt":
        return open(path, "rb", buffering=0)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    generic_read, share_all, open_existing = 0x80000000, 0x1 | 0x2 | 0x4, 3
    handle = create(str(path), generic_read, share_all, None, open_existing, 0, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return open(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb", buffering=0)


REPLACED_CHECK_S = 1.0


class PerceptionTailReader:
    """Incrementally parse perception frames appended to a log file.

    The log stays open between polls. Opening it for every poll (~100 a second) had the
    virus scanner look at the game's growing log each time: 21% of a core while driving,
    taken from the game (2026-12-22).
    """

    def __init__(self, path: str | Path, encoding: str = "utf-8") -> None:
        self.path = Path(path)
        self.encoding = encoding
        self._stream: BinaryIO | None = None
        self._offset = 0
        self._buffer = b""
        self._next_check = 0.0

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def _open(self) -> bool:
        """The log is open and still the file at this path (a new game start may replace it)."""
        now = time.monotonic()
        if self._stream is not None and now >= self._next_check:
            self._next_check = now + REPLACED_CHECK_S
            try:
                same = os.path.samestat(os.fstat(self._stream.fileno()), self.path.stat())
            except OSError:
                same = False
            if not same:
                self.close()
                self._offset, self._buffer = 0, b""
        if self._stream is None:
            try:
                self._stream = open_shared(self.path)
            except OSError:
                return False
            self._next_check = now + REPLACED_CHECK_S
        return True

    def seek_to_end(self) -> None:
        self._buffer = b""
        self._offset = os.fstat(self._stream.fileno()).st_size if self._open() else 0

    def poll(self) -> list[PerceptionFrame]:
        frames: list[PerceptionFrame] = []
        if not self._open():
            return frames
        size = os.fstat(self._stream.fileno()).st_size
        if size < self._offset:         # emptied by a new game start
            self._offset, self._buffer = 0, b""
        if size == self._offset:
            return frames
        self._stream.seek(self._offset)
        chunk = self._stream.read(size - self._offset)
        self._offset += len(chunk)
        self._buffer += chunk
        last_newline = self._buffer.rfind(b"\n")
        if last_newline < 0:
            return frames
        complete, self._buffer = self._buffer[:last_newline], self._buffer[last_newline + 1:]
        for line in complete.decode(self.encoding, errors="replace").splitlines():
            frame = parse_percept_line(line)
            if frame is not None:
                frames.append(frame)
        return frames


def main() -> None:
    """Read perception frames from a log and report what the sensors saw."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="path to cleo_redux.log")
    parser.add_argument("--frames", type=int, default=0,
                        help="print this many parsed frames, newest last")
    args = parser.parse_args()

    frames = read_perceptions(args.log)
    if not frames:
        print("no perception frames found - is gtasa_perception.js installed and the game running?")
        return

    for key, value in summary(frames).items():
        print(f"{key}: {value:.6f}")

    cameras = sorted({frame.camera for frame in frames})
    print(f"camera states: {', '.join(cameras)}")
    if any(RAY_FAILED in row for frame in frames for row in frame.rays):
        print("warning: at least one raycast failed; those rays are reported as -1, not as blocked")

    if args.frames > 0:
        print()
        for frame in frames[-args.frames:]:
            car = frame.nearest_car
            car_text = (f"car range={car.range} front={car.front} left={car.left}"
                        if car else "car: none")
            ped = frame.nearest_ped
            ped_text = (f"ped range={ped.range}" if ped else "ped: none")
            clear = sum(1 for row in frame.rays for value in row if value == RAY_CLEAR)
            blocked = sum(1 for row in frame.rays for value in row if value == RAY_BLOCKED)
            print(f"tick={frame.tick} cam={frame.camera} clear={clear} blocked={blocked} "
                  f"{car_text} {ped_text} photo={int(frame.photo)}")


def summary(frames: list[PerceptionFrame]) -> dict[str, float]:
    """Aggregate a session's perception frames into reviewable counts."""
    if not frames:
        return {"frames": 0.0}
    rays = [value for frame in frames for row in frame.rays for value in row]
    car_ranges = [f.nearest_car.range for f in frames if f.nearest_car]
    ped_ranges = [f.nearest_ped.range for f in frames if f.nearest_ped]
    failed = sum(1 for value in rays if value == RAY_FAILED)
    clear = sum(1 for value in rays if value == RAY_CLEAR)
    roads = [f.road for f in frames if f.road]
    damaged = sum(1 for f in frames if f.car_health and f.car_health.damaged)
    return {
        "frames": float(len(frames)),
        "ray_probes": float(len(rays)),
        "rays_clear": float(clear),
        "rays_blocked": float(len(rays) - clear - failed),
        "rays_failed": float(failed),
        "frames_with_car": float(len(car_ranges)),
        "frames_with_ped": float(len(ped_ranges)),
        "nearest_car_range": min(car_ranges) if car_ranges else -1.0,
        "nearest_ped_range": min(ped_ranges) if ped_ranges else -1.0,
        "photos": float(sum(1 for f in frames if f.photo)),
        "camera_first_person": float(sum(1 for f in frames if f.camera == "first-person")),
        "frames_with_road": float(len(roads)),
        "damage_frames": float(damaged),
    }


if __name__ == "__main__":
    main()

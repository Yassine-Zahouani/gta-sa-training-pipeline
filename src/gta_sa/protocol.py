"""Versioned, fail-closed JSON protocol for a future local GTA bridge.

This module deliberately implements data validation only. It does not perform
IPC, read process memory, send input, or mutate game state.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 64 * 1024


class ProtocolError(ValueError):
    """Raised when a bridge message violates the protocol contract."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError(f"{field} must be finite")
    return number


def _sequence(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError("sequence must be a non-negative integer")
    return value


@dataclass(frozen=True)
class Observation:
    """One timestamped frame/state sample from the game-side bridge."""

    sequence: int
    timestamp: float
    in_vehicle: bool
    speed_mps: float
    steering: float
    throttle: float

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Observation":
        expected = {
            "version", "sequence", "timestamp", "in_vehicle", "speed_mps",
            "steering", "throttle",
        }
        if set(payload) != expected:
            raise ProtocolError("observation fields do not match protocol schema")
        if payload["version"] != PROTOCOL_VERSION:
            raise ProtocolError("unsupported protocol version")
        if not isinstance(payload["in_vehicle"], bool):
            raise ProtocolError("in_vehicle must be boolean")
        speed = _finite_number(payload["speed_mps"], "speed_mps")
        steering = _finite_number(payload["steering"], "steering")
        throttle = _finite_number(payload["throttle"], "throttle")
        if speed < 0 or speed > 200:
            raise ProtocolError("speed_mps outside supported range [0, 200]")
        if not -1 <= steering <= 1:
            raise ProtocolError("steering outside supported range [-1, 1]")
        if not -1 <= throttle <= 1:
            raise ProtocolError("throttle outside supported range [-1, 1]")
        return cls(
            sequence=_sequence(payload["sequence"]),
            timestamp=_finite_number(payload["timestamp"], "timestamp"),
            in_vehicle=payload["in_vehicle"],
            speed_mps=speed,
            steering=steering,
            throttle=throttle,
        )

    @classmethod
    def from_json(cls, data: bytes | str) -> "Observation":
        if isinstance(data, bytes):
            if len(data) > MAX_MESSAGE_BYTES:
                raise ProtocolError("message exceeds size limit")
            try:
                data = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ProtocolError("message must be UTF-8") from exc
        elif not isinstance(data, str):
            raise ProtocolError("message must be bytes or string")
        if len(data.encode("utf-8")) > MAX_MESSAGE_BYTES:
            raise ProtocolError("message exceeds size limit")
        try:
            payload = json.loads(data, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProtocolError("message is not valid strict JSON") from exc
        if not isinstance(payload, dict):
            raise ProtocolError("observation must be a JSON object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class ActionCommand:
    """Bounded control request; not dispatched to the game by this package."""

    sequence: int
    throttle: float
    steering: float
    enabled: bool = False

    def __post_init__(self) -> None:
        _sequence(self.sequence)
        throttle = _finite_number(self.throttle, "throttle")
        steering = _finite_number(self.steering, "steering")
        if not -1 <= throttle <= 1 or not -1 <= steering <= 1:
            raise ProtocolError("action values must be within [-1, 1]")
        if not isinstance(self.enabled, bool):
            raise ProtocolError("enabled must be boolean")

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": PROTOCOL_VERSION,
                "sequence": self.sequence,
                "throttle": float(self.throttle),
                "steering": float(self.steering),
                "enabled": self.enabled,
            },
            separators=(",", ":"),
            allow_nan=False,
        )

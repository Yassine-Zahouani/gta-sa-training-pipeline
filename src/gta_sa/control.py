"""Opt-in pymem transport for the CLEO Redux pad control companion.

Nothing connects or enables control at import time. The game-side script must be
installed, control must be explicitly enabled by the caller, and the caller must
provide the address printed by that script. Memory is restricted to its 32-byte
scratch allocation; never use this module with guessed process offsets.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bridge import _decode_log_message

CONTROL_PREFIX = "GTA_SA_CONTROL "
BLOCK_SIZE = 32
# Protocol version 2 (2026-11-25): a 64-byte block whose bytes 32-51 carry a spawn
# pose (f32 x, y, z, nx, ny) for CMD_CUSTOM_SPAWN - spawning anywhere on the road
# map (traffic-light approaches) instead of only at the script's scenario table.
BLOCK_SIZE_V2 = 64
SPAWN_OFFSET = 32
CMD_CUSTOM_SPAWN = 250
STATUS_APPLIED = 1
STATUS_DEADMAN = 2
STATUS_RELEASED = 4

# Scratch-block byte 3: one-shot autopilot commands (the script resets it to 0).
AUTOPILOT_ENABLE = 1
AUTOPILOT_DISABLE = 2
CMD_RESET_SCENARIO_BASE = 10


class ControlError(RuntimeError):
    """Invalid or unavailable control transport."""


@dataclass(frozen=True)
class ControlEvent:
    address: int
    size: int
    version: int


def parse_control_line(line: str) -> ControlEvent | None:
    """Extract and validate an allocation event, ignoring unrelated log lines."""
    index = line.find(CONTROL_PREFIX)
    if index < 0:
        return None
    raw = line[index + len(CONTROL_PREFIX):].strip()
    # If the candidate was logged as an escaped JSON string by CLEO Redux:
    if raw.startswith('"') and raw.endswith('"'):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = raw[1:-1]
    elif raw.endswith('"') and not raw.startswith('"'):
        raw = raw[:-1]
    text = _decode_log_message(raw).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ControlError("malformed GTA_SA_CONTROL payload") from exc
    if not isinstance(payload, dict) or payload.get("event") != "allocated":
        return None
    if set(payload) != {"version", "event", "address", "size"}:
        raise ControlError("allocation event fields mismatch")
    address, size, version = payload["address"], payload["size"], payload["version"]
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (address, size, version)):
        raise ControlError("allocation event values must be integers")
    if (version, size) not in ((1, BLOCK_SIZE), (2, BLOCK_SIZE_V2)) or not 0 < address <= 0xFFFFFFFF:
        raise ControlError("unsupported control allocation")
    return ControlEvent(address=address, size=size, version=version)


def find_control_event(path: str | Path) -> ControlEvent:
    """Find the most recent valid allocation event in a CLEO log."""
    # Searched as bytes from the end: the log of a long session is hundreds of MB, and
    # reading it line by line kept every start waiting.
    with Path(path).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            found = None
        else:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as log:
                found, end = None, len(log)
                while found is None and (at := log.rfind(CONTROL_PREFIX.encode(), 0, end)) >= 0:
                    start = log.rfind(b"\n", 0, at) + 1
                    stop = log.find(b"\n", at)
                    line = log[start:stop if stop >= 0 else len(log)]
                    found = parse_control_line(line.decode("utf-8", errors="replace"))
                    end = start
    if found is None:
        raise ControlError("no GTA_SA_CONTROL allocation event found; is gtasa_control.js running?")
    return found


class MemoryActionTransport:
    """Explicit, bounded action writer over the script-owned scratch allocation."""
    def __init__(self, process: Any, address: int, enabled: bool = False, timeout: float = 0.5,
                 size: int = BLOCK_SIZE):
        if isinstance(address, bool) or not isinstance(address, int) or not 0 < address <= 0xFFFFFFFF:
            raise ValueError("address must be a valid 32-bit allocation address")
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be finite and positive")
        self.process = process
        self.address = address
        self.enabled = bool(enabled)
        self.timeout = timeout
        self.sequence = 0
        self.heartbeat = 0
        self.size = size

    @classmethod
    def attach(cls, address: int, enabled: bool = False, timeout: float = 0.5, size: int = BLOCK_SIZE):
        """Attach to the named GTA SA process using optional pymem dependency."""
        if not enabled:
            raise ControlError("attach requires explicit enabled=True")
        try:
            import pymem
            import pymem.exception
        except ImportError as exc:
            raise ControlError("install pymem to use the live control transport") from exc
        try:
            process = pymem.Pymem("gta_sa.exe")
        except Exception as exc:
            not_found = isinstance(exc, pymem.exception.ProcessNotFound)
            if not_found:
                raise ControlError(
                    "gta_sa.exe is not running; start the game first") from exc
            # Windows sometimes denies PROCESS_ALL_ACCESS on the game process
            # (e.g. the game is elevated but this console is not, or a
            # protection layer refuses debug access) while plain read/write
            # access is still allowed. The transport only touches its own
            # 32-byte scratch allocation, so reduced rights are enough.
            process = _open_gta_sa_reduced()
            if process is None:
                raise ControlError(
                    "could not attach to gta_sa.exe: Windows denied access to the"
                    " game process. Likely causes: the game was launched 'as"
                    " administrator' while this console is not elevated - restart"
                    " the game normally, or run this command from an administrator"
                    " console.") from exc
        return cls(process, address, enabled=True, timeout=timeout, size=size)

    def _write(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > getattr(self, "size", BLOCK_SIZE):
            raise ControlError("write outside owned control block")
        self.process.write_bytes(self.address + offset, data, len(data))

    def _read(self, offset: int, size: int) -> bytes:
        if offset < 0 or offset + size > getattr(self, "size", BLOCK_SIZE):
            raise ControlError("read outside owned control block")
        return bytes(self.process.read_bytes(self.address + offset, size))

    def send(self, throttle: float, steer: float) -> int:
        if not self.enabled:
            raise ControlError("control transport is disabled")
        for value, name in ((throttle, "throttle"), (steer, "steer")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [-1, 1]")
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        self.heartbeat = (self.heartbeat + 1) & 0xFFFFFFFF
        self._write(4, self.sequence.to_bytes(4, "little"))
        self._write(8, self.heartbeat.to_bytes(4, "little"))
        import struct
        self._write(12, struct.pack("<ff", float(throttle), float(steer)))
        self._write(0, b"\x01")
        return self.sequence

    def status(self) -> tuple[int, int]:
        status = self._read(1, 1)[0]
        ack = int.from_bytes(self._read(20, 4), "little")
        return status, ack

    def ack_timing(self) -> tuple[int, int, int, int]:
        """Return (status, ack_seq, ack_timestamp_ms, ack_tick)."""
        status = self._read(1, 1)[0]
        raw = self._read(20, 12)
        ack_seq = int.from_bytes(raw[0:4], "little")
        ack_timestamp_ms = int.from_bytes(raw[4:8], "little")
        ack_tick = int.from_bytes(raw[8:12], "little")
        return status, ack_seq, ack_timestamp_ms, ack_tick

    def barrier_hit(self) -> bool:
        """Read and consume the game's latched collision flag (scratch byte 2)."""
        hit = self._read(2, 1)[0] == 1
        if hit:
            self.clear_barrier()
        return bool(hit)

    def clear_barrier(self) -> None:
        self._write(2, b"\x00")

    def request_reset(self, scenario_idx: int = 0) -> None:
        """Queue a one-shot scenario reset command.

        The game-side script teleports the vehicle to the specified scenario,
        zeros velocity, fixes damage, and resets byte 3 to 0.
        """
        if not self.enabled:
            raise ControlError("control transport is disabled")
        cmd = CMD_RESET_SCENARIO_BASE + int(scenario_idx)
        self._write(3, bytes([cmd & 0xFF]))

    def request_spawn(self, x: float, y: float, z: float, nx: float, ny: float) -> None:
        """Queue a teleport to road point (x, y, z) facing (nx, ny), right lane (protocol v2)."""
        if not self.enabled:
            raise ControlError("control transport is disabled")
        if getattr(self, "size", BLOCK_SIZE) < BLOCK_SIZE_V2:
            raise ControlError("custom spawns need the v2 control script (64-byte block); "
                               "copy bridge/gtasa_control.js to the game's cleo folder")
        import struct
        self._write(SPAWN_OFFSET, struct.pack("<fffff", x, y, z, nx, ny))
        self._write(3, bytes([CMD_CUSTOM_SPAWN]))

    def is_reset_pending(self) -> bool:
        """Return True if a scenario reset command has not yet been cleared by the game."""
        try:
            return int(self._read(3, 1)[0]) >= CMD_RESET_SCENARIO_BASE
        except Exception:
            return False

    def set_autopilot(self, action: int) -> None:
        """Queue a one-shot autopilot command (AUTOPILOT_ENABLE / _DISABLE).

        The game-side script applies the command on its next tick and resets
        byte 3 to 0. This is the replacement for the retired J-key hotkey.
        """
        if action not in (AUTOPILOT_ENABLE, AUTOPILOT_DISABLE):
            raise ValueError("autopilot action must be AUTOPILOT_ENABLE or AUTOPILOT_DISABLE")
        if not self.enabled:
            raise ControlError("control transport is disabled")
        self._write(3, bytes([action]))

    def stop(self) -> None:
        """Revoke control and zero the command axes immediately.

        Best-effort: if the game process has died (or its memory is no longer
        writable, e.g. it crashed) there is nothing left to revoke - the
        dead-man heartbeat already released every key the moment Python stopped
        writing. Swallowing the write failure here keeps close() from masking
        the real error (2026-10-26: MemoryWriteError error 5 on a crashed game)."""
        try:
            self._write(0, b"\x00")
            import struct
            self._write(12, struct.pack("<ff", 0.0, 0.0))
        except Exception:
            pass
        finally:
            self.enabled = False

    def wait_ack(self, sequence: int | None = None) -> bool:
        expected = self.sequence if sequence is None else sequence
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            status, ack = self.status()
            if status == STATUS_DEADMAN or status == STATUS_RELEASED:
                return False
            if status == STATUS_APPLIED and ack == expected:
                return True
            time.sleep(0.01)
        return False


def _open_gta_sa_reduced():
    """Open gta_sa.exe with only the rights the scratch-block transport needs:
    PROCESS_VM_OPERATION (0x0008), PROCESS_VM_READ (0x0010),
    PROCESS_VM_WRITE (0x0020) and PROCESS_QUERY_INFORMATION (0x0400).

    Returns a pymem.Pymem lookalike or None when even reduced access fails.
    """
    try:
        import pymem
        import pymem.process
        access = 0x0008 | 0x0010 | 0x0020 | 0x0400
        entry = pymem.process.process_from_name("gta_sa.exe", False, True)
        if entry is None:
            return None
        process = pymem.Pymem()
        process.process_id = entry.th32ProcessID
        process.process_handle = pymem.process.open(
            process.process_id, debug=False, process_access=access)
        if not process.process_handle:
            return None
        process.check_wow64()
        return process
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    """Commandline autopilot control against a live gtasa_control.js install.

    Requires the game to be running and the log path of its CLEO bridge:

        python -m src.gta_sa.control --log "<game>/cleo_redux.log" autopilot-on
        python -m src.gta_sa.control --log "<game>/cleo_redux.log" autopilot-off
        python -m src.gta_sa.control --log "<game>/cleo_redux.log" status
    """
    parser = argparse.ArgumentParser(prog="src.gta_sa.control", description="GTA SA control/autopilot helper")
    parser.add_argument("--log", required=True, help="path to the game's cleo_redux.log")
    parser.add_argument("command", choices=("autopilot-on", "autopilot-off", "status"))
    args = parser.parse_args(argv)

    event = find_control_event(args.log)
    transport = MemoryActionTransport.attach(event.address, enabled=True)
    try:
        if args.command == "autopilot-on":
            transport.set_autopilot(AUTOPILOT_ENABLE)
            print("autopilot: enable command written to byte 3")
        elif args.command == "autopilot-off":
            transport.set_autopilot(AUTOPILOT_DISABLE)
            print("autopilot: disable command written to byte 3")
        else:
            status, ack = transport.status()
            print(f"status={status} ack_seq={ack}")
    finally:
        transport.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

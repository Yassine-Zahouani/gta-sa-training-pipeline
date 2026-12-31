"""Read-only telemetry transport for the CLEO Redux game-side bridge.

CLEO Redux runs an ES2020 JavaScript runtime inside the game process. Its
documentation is explicit that it is *not* Node.js: scripts have no socket and
no general file-system API. The one documented, supported way for a script to
emit data is ``log()``, which appends to ``cleo_redux.log``. This module reads
that log, extracts bridge records, and validates them with the same strict
schema used everywhere else in this package.

Nothing here launches, attaches to, injects into, or writes to the game. It
only reads a log file the user points it at.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .protocol import MAX_MESSAGE_BYTES, Observation, ProtocolError

BRIDGE_PREFIX = "GTA_SA_BRIDGE "
BRIDGE_MARKER = "GTA_SA_BRIDGE"
BRIDGE_ERROR_PREFIX = "error:"
# Backslash followed by a quote, as CLEO Redux writes it inside a logged
# message. Built with chr() so the escape cannot decay when this file is edited.
BACKSLASH_QUOTE = chr(92) + chr(34)
# Diagnostic channel. Deliberately does NOT contain BRIDGE_MARKER, so a
# diagnostic line can never be mistaken for a telemetry record.
DIAG_PREFIX = "GTA_SA_DIAG "


class BridgeScriptError(ProtocolError):
    """Raised when the in-game script reports its own failure through the log."""


def _decode_log_message(text: str) -> str:
    """Decode the escaping CLEO Redux applies to ``log()`` output.

    Redux does not write the message verbatim. It writes a quoted JSON string
    literal, so a record appears on disk as::

        HH:MM:SS [INFO] ["script"] "GTA_SA_BRIDGE {\"version\":1,...}"

    Inner quotes are backslash-escaped and the whole message carries surrounding
    quotes. Taking the text after the prefix verbatim therefore yields invalid
    JSON. This unwraps that encoding, and passes through text that is not escaped
    so a plain/legacy payload still parses.
    """
    candidate = text.rstrip()
    if not candidate:
        return text
    if BACKSLASH_QUOTE in candidate:
        # Escaped message: unwrap it as a JSON string literal.
        trimmed = candidate[:-1] if candidate.endswith('"') else candidate
        try:
            decoded = json.loads('"' + trimmed + '"')
        except json.JSONDecodeError:
            return text
        return decoded if isinstance(decoded, str) else text
    # Unescaped message. Redux still wraps it in quotes, so drop the wrapper 
    # when it is unambiguously the only quote present (e.g. a diagnostic such
    # as "script loaded; host=sa"). Unescaped JSON is left untouched because it
    # contains many quotes and does not end with one.
    if candidate.endswith('"') and candidate.count('"') == 1:
        return candidate[:-1]
    return text


def extract_diag(line: str, prefix: str = DIAG_PREFIX) -> Optional[str]:
    """Return the message from a bridge diagnostic line, or None.

    Diagnostics are how the in-game script reports that it loaded and which API
    it resolved. They are separate from telemetry so a script that runs but
    emits nothing is distinguishable from one that never executed.
    """
    if not isinstance(line, str):
        raise ProtocolError("log line must be text")
    index = line.find(prefix)
    if index < 0:
        return None
    return _decode_log_message(line[index + len(prefix):]).strip()


def parse_bridge_line(line: str, prefix: str = BRIDGE_PREFIX) -> Optional[Observation]:
    """Return the Observation in a log line, or None for unrelated game log lines.

    Lines that carry our marker are treated strictly, so a truncated or corrupt
    record surfaces instead of being silently dropped. Lines without the marker
    are third-party log noise (CLEO and other mods share this file) and are
    ignored. The in-game script's own error reports raise BridgeScriptError.
    """
    if not isinstance(line, str):
        raise ProtocolError("log line must be text")
    index = line.find(prefix)
    if index < 0:
        if BRIDGE_MARKER in line:
            raise ProtocolError("bridge line is truncated or missing its payload separator")
        return None
    payload = _decode_log_message(line[index + len(prefix):]).strip()
    if not payload:
        raise ProtocolError("bridge line has no payload")
    if payload.startswith(BRIDGE_ERROR_PREFIX):
        raise BridgeScriptError(f"in-game bridge script reported: {payload[len(BRIDGE_ERROR_PREFIX):].strip()}")
    return Observation.from_json(payload)


class LogTailReader:
    """Incrementally read bridge records appended to a log file.

    The reader tracks a byte offset, tolerates the game writing partial lines,
    and re-reads from the start if the log is truncated or rotated. The pending
    buffer is bounded so a log that never emits a newline cannot grow without
    limit.
    """

    def __init__(self, path: str | Path, prefix: str = BRIDGE_PREFIX, encoding: str = "utf-8") -> None:
        self.path = Path(path)
        self.prefix = prefix
        self.encoding = encoding
        self._offset = 0
        self._buffer = ""
        self.skipped_lines = 0
        self.diagnostics: list[str] = []
        self.errors: list[str] = []

    def reset(self) -> None:
        self._offset = 0
        self._buffer = ""
        self.skipped_lines = 0
        self.diagnostics = []
        self.errors = []

    def seek_to_end(self) -> None:
        """Skip records already present, so only newly appended ones are read."""
        self._buffer = ""
        self._offset = self.path.stat().st_size if self.path.is_file() else 0

    def poll(self) -> list[Observation]:
        """Return every complete bridge record written since the previous poll.

        Reading and parsing happen eagerly, so the offset only advances once the
        batch has been fully parsed: a caller that abandons the result cannot lose
        records it never saw.
        """
        observations: list[Observation] = []
        if not self.path.is_file():
            return observations
        size = self.path.stat().st_size
        if size < self._offset:
            # Truncated or replaced by the game restarting.
            self._offset = 0
            self._buffer = ""
        with self.path.open("r", encoding=self.encoding, errors="replace") as stream:
            stream.seek(self._offset)
            chunk = stream.read()
            self._offset = stream.tell()
        if not chunk:
            return observations
        self._buffer += chunk
        last_newline = self._buffer.rfind("\n")
        if last_newline < 0:
            if len(self._buffer) > MAX_MESSAGE_BYTES:
                # A record never terminated; drop it rather than grow forever.
                self._buffer = ""
                self.skipped_lines += 1
            return observations
        complete, self._buffer = self._buffer[:last_newline], self._buffer[last_newline + 1:]
        for line in complete.splitlines():
            diag = extract_diag(line)
            if diag is not None:
                self.diagnostics.append(diag)
                continue
            try:
                observation = parse_bridge_line(line, self.prefix)
            except BridgeScriptError as error:
                # A script error report must be visible without destroying the
                # telemetry around it. The byte offset has already advanced past
                # this chunk, so letting the exception escape here would discard
                # every valid record read alongside it - permanent, silent loss.
                self.errors.append(str(error))
                continue
            if observation is not None:
                observations.append(observation)
        return observations

    def collect(self) -> list[Observation]:
        """Return all currently available observations as a list."""
        return self.poll()

    def take_errors(self) -> list[str]:
        """Return and clear error reports collected since the previous call."""
        pending, self.errors = self.errors, []
        return pending

"""Exit 0 when the game's camera plugin is delivering new frames, 1 otherwise.

The game can sit on its pause menu with its scripts (and the log) still running but
nothing rendered (2026-12-13); only an advancing camera frame id proves it is live.
usage: python tools/camera_alive.py [seconds=3]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gta_sa.camera import RgbCameraReader  # noqa: E402

wait = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
try:
    reader = RgbCameraReader()
    first = reader.get_latest_frame()[1]
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        time.sleep(0.2)
        if reader.get_latest_frame()[1] != first:
            sys.exit(0)
except Exception as error:      # plugin not loaded yet / game starting
    print(f"camera not available: {error}")
sys.exit(1)

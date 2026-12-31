"""
Zero-copy Named Shared Memory reader for the GTA San Andreas Camera Feed.
Compatible with the 84x84 grayscale frame payload (7,080 bytes).
"""
import ctypes
import mmap
import time
from typing import Optional
import numpy as np

SHM_TAG = "Local\\GTASA_Camera_SHM"
TARGET_W = 84
TARGET_H = 84
PIXEL_COUNT = TARGET_W * TARGET_H


class CameraFrameSHM(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("frame_id", ctypes.c_uint64),
        ("timestamp_ms", ctypes.c_uint64),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("commit_seq", ctypes.c_uint32),
        ("pixels", ctypes.c_uint8 * PIXEL_COUNT),
    ]


class CameraReader:
    """Zero-copy memory mapped consumer for in-game camera frames."""

    def __init__(self, tag: str = SHM_TAG):
        self.tag = tag
        self._shm: Optional[mmap.mmap] = None
        self._struct: Optional[CameraFrameSHM] = None
        self._last_frame_id: int = 0

    def attach(self) -> bool:
        """Attempt to open existing shared memory block."""
        if self._shm is not None:
            return True
        try:
            # Open existing mapping (size 0 opens existing size)
            self._shm = mmap.mmap(-1, ctypes.sizeof(CameraFrameSHM), self.tag)
            self._struct = CameraFrameSHM.from_buffer(self._shm)
            return True
        except Exception:
            self._shm = None
            self._struct = None
            return False

    def get_latest_frame(self) -> tuple[np.ndarray, int, int]:
        """Poll the latest available frame with lock-free sequence verification.

        Returns:
            (tensor_array, frame_id, timestamp_ms)
            where tensor_array has shape (1, 84, 84) and values in [0.0, 1.0].
        """
        if self._struct is None and not self.attach():
            raise RuntimeError("GTA camera shared memory is unavailable")

        try:
            # Seqlock commit protocol: verify frame was committed cleanly without torn writes
            for _ in range(5):
                seq_before = int(self._struct.commit_seq)
                if seq_before & 1:
                    # Writer currently writing; spin briefly
                    time.sleep(0.001)
                    continue
                frame_id = int(self._struct.frame_id)
                timestamp_ms = int(self._struct.timestamp_ms)
                width, height = int(self._struct.width), int(self._struct.height)
                if frame_id <= 0 or (width, height) != (TARGET_W, TARGET_H):
                    raise RuntimeError(f"invalid GTA camera frame metadata: id={frame_id}, size={width}x{height}")
                raw = np.frombuffer(self._struct.pixels, dtype=np.uint8).copy().reshape((1, TARGET_H, TARGET_W))
                seq_after = int(self._struct.commit_seq)
                if seq_before == seq_after and not (seq_after & 1):
                    norm = raw.astype(np.float32) * (1.0 / 255.0)
                    return norm, frame_id, timestamp_ms
                time.sleep(0.001)

            # Fallback if seqlock did not converge
            raw = np.frombuffer(self._struct.pixels, dtype=np.uint8).copy().reshape((1, TARGET_H, TARGET_W))
            norm = raw.astype(np.float32) * (1.0 / 255.0)
            return norm, int(self._struct.frame_id), int(self._struct.timestamp_ms)
        except (ValueError, BufferError) as exc:
            raise RuntimeError("could not read GTA camera frame") from exc

    def close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
            self._struct = None


# ── Colour feed (gtasa_camera.asi, 2026-11-24) ───────────────────────────────
# A second shared-memory block next to the grey one: RGB_W x RGB_H x 3 bytes, R,G,B,
# top row first, plus a Unix-ms wall-clock stamp (the clock the perception script
# stamps its frames with) so images pair with the game's light phase for labels.
RGB_SHM_TAG = "Local\\GTASA_Camera_RGB_SHM"
RGB_W = 320
RGB_H = 320
RGB_BYTES = RGB_W * RGB_H * 3


def _colour_struct(width: int, height: int) -> type:
    """ctypes layout of a colour feed block (same header for every colour feed)."""
    class _Colour(ctypes.Structure):
        _pack_ = 1
        _fields_ = [
            ("frame_id", ctypes.c_uint64),
            ("timestamp_ms", ctypes.c_uint64),
            ("unix_ms", ctypes.c_uint64),
            ("width", ctypes.c_uint32),
            ("height", ctypes.c_uint32),
            ("channels", ctypes.c_uint32),
            ("commit_seq", ctypes.c_uint32),
            ("pixels", ctypes.c_uint8 * (width * height * 3)),
        ]
    return _Colour


CameraRgbSHM = _colour_struct(RGB_W, RGB_H)

# Road feed (2026-11-29): the road ahead of the car for the lane detector, from the
# lower part of the screen (crop in <game dir>/gtasa_camera_road_crop.txt).
ROAD_SHM_TAG = "Local\\GTASA_Camera_Road_SHM"
ROAD_W = 160
ROAD_H = 96
CameraRoadSHM = _colour_struct(ROAD_W, ROAD_H)


class RgbCameraReader:
    """Reader for the colour feed: ``(uint8 array (H, W, 3), frame_id, unix_ms)``."""

    WIDTH, HEIGHT, STRUCT = RGB_W, RGB_H, CameraRgbSHM

    def __init__(self, tag: str = RGB_SHM_TAG):
        self.tag = tag
        self._shm: Optional[mmap.mmap] = None
        self._struct = None

    def attach(self) -> bool:
        if self._shm is not None:
            return True
        try:
            self._shm = mmap.mmap(-1, ctypes.sizeof(self.STRUCT), self.tag)
            self._struct = self.STRUCT.from_buffer(self._shm)
            return True
        except Exception:
            self._shm, self._struct = None, None
            return False

    def get_latest_frame(self) -> tuple[np.ndarray, int, int]:
        """The newest committed colour frame. Raises if the plugin is not writing it."""
        if self._struct is None and not self.attach():
            raise RuntimeError("GTA colour camera shared memory is unavailable")
        s = self._struct
        for _ in range(20):
            seq_before = int(s.commit_seq)
            if seq_before & 1:
                time.sleep(0.001)
                continue
            frame_id, unix_ms = int(s.frame_id), int(s.unix_ms)
            shape = (int(s.height), int(s.width), int(s.channels))
            if frame_id <= 0 or shape != (self.HEIGHT, self.WIDTH, 3):
                raise RuntimeError(f"no colour frames yet (id={frame_id}, shape={shape}); "
                                   "is the updated gtasa_camera.asi installed and the game restarted?")
            img = np.frombuffer(s.pixels, dtype=np.uint8).reshape(shape).copy()
            if int(s.commit_seq) == seq_before:
                return img, frame_id, unix_ms
            time.sleep(0.001)
        raise RuntimeError("colour frame kept changing while being read")

    def close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm, self._struct = None, None


class RoadCameraReader(RgbCameraReader):
    """Reader for the road feed (lane detector input), same interface as RgbCameraReader."""

    WIDTH, HEIGHT, STRUCT = ROAD_W, ROAD_H, CameraRoadSHM

    def __init__(self, tag: str = ROAD_SHM_TAG):
        super().__init__(tag)

"""Webcam (OpenCV / AVFoundation) and image loading for SmartScale AI.

The webcam is only read while the user has pressed Start Camera. Frames stay in memory;
nothing is saved automatically and nothing leaves the computer.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:                                          # HEIC/HEIF photographs from the iPhone
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:                           # pragma: no cover
    pass

PERMISSION_HINT = ("Camera not available. If macOS asked for permission, allow it; otherwise open "
                   "System Settings > Privacy & Security > Camera and enable your terminal app, "
                   "then press Start Camera again.")


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """OpenCV delivers BGR; PIL and the model expect RGB."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def frame_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(bgr_to_rgb(frame_bgr))


def load_image_file(path: str | Path) -> Image.Image:
    """Photograph from disk (JPEG/PNG/HEIC) with EXIF orientation applied, as RGB."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.convert("RGB")
    except Exception as e:                                      # noqa: BLE001
        raise ValueError(f"Cannot open this image file ({type(e).__name__}).") from None


class Camera:
    """Background thread keeps only the newest frame, so the GUI never blocks."""

    def __init__(self, index: int = 0):
        self.index = index
        self.cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._failures = 0
        self.error = ""

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> bool:
        if self._running:
            return True
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            self.error = PERMISSION_HINT
            return False
        self.cap, self._running, self._failures, self.error = cap, True, 0, ""
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                with self._lock:
                    self._frame, self._failures = frame, 0
            else:
                self._failures += 1
                if self._failures > 30:                         # ~ camera unplugged / permission revoked
                    self.error = "Camera stopped delivering frames (disconnected?)."
                    self._running = False
                time.sleep(0.03)

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False
        time.sleep(0.05)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self._lock:
            self._frame = None

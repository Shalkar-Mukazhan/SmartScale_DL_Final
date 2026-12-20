"""Experimental weight input: trackpad sensor (via a native helper), manual entry, calibration.

EXPERIMENTAL SCALE - NOT FOR COMMERCIAL MEASUREMENTS.
The helper (demo/trackpad/TrackpadHelper.swift) only reports a RAW pressure number.
Python turns it into grams ONLY after the user has calibrated with a real reference mass;
before that the display says "calibration required" and no grams are shown.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELPER_SOURCE = HERE / "trackpad" / "TrackpadHelper.swift"
HELPER_BINARY = HERE / "trackpad" / "build" / "trackpad_helper"
CALIBRATION_FILE = HERE / "local" / "trackpad_calibration.json"     # device-specific, git-ignored

TRACKPAD, MANUAL, UNAVAILABLE = "TRACKPAD", "MANUAL", "UNAVAILABLE"

# What the weight display shows (one state at a time; grams only when calibrated)
NO_SENSOR, NO_CONTACT, RAW, LIVE, LOCKED = "NO SENSOR", "NO CONTACT", "RAW", "LIVE", "LOCKED"
MANUAL_EMPTY, MANUAL_SET = "MANUAL", "MANUAL"


# ------------------------------------------------------------------ calibration
@dataclass
class Calibration:
    """grams = (raw - zero_raw) * grams_per_unit, fitted from user-entered reference masses."""
    zero_raw: float = 0.0
    grams_per_unit: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.grams_per_unit is not None and self.grams_per_unit > 0

    def to_grams(self, raw: float) -> float | None:
        return (raw - self.zero_raw) * self.grams_per_unit if self.calibrated else None

    @staticmethod
    def fit(zero_raw: float, pairs: list[tuple[float, float]], min_delta: float = 1.0) -> "Calibration":
        """pairs = [(reference_mass_g, raw_reading)]. Least squares through the zero point."""
        if not pairs:
            raise ValueError("Add at least one measurement with a known reference mass.")
        num = den = 0.0
        for mass, raw in pairs:
            if not (math.isfinite(mass) and mass > 0):
                raise ValueError("Reference mass must be a positive number of grams.")
            delta = raw - zero_raw
            if delta < min_delta:
                raise ValueError("The reading barely changed from zero. Keep finger contact, place the "
                                 "reference object and wait for a stable reading.")
            num += mass * delta
            den += delta * delta
        return Calibration(zero_raw, num / den)

    def save(self, path: Path = CALIBRATION_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"zero_raw": self.zero_raw, "grams_per_unit": self.grams_per_unit}))

    @staticmethod
    def load(path: Path = CALIBRATION_FILE) -> "Calibration":
        try:
            d = json.loads(path.read_text())
            return Calibration(float(d["zero_raw"]), float(d["grams_per_unit"]))
        except (OSError, ValueError, KeyError, TypeError):
            return Calibration()


class StableDetector:
    """Stable = the last `window` readings stay within a tolerance (heuristic, not metrology)."""

    def __init__(self, window: int = 12, abs_tol: float = 1.0, rel_tol: float = 0.02):
        self.values: deque[float] = deque(maxlen=window)
        self.abs_tol, self.rel_tol = abs_tol, rel_tol

    def add(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()

    @property
    def stable(self) -> bool:
        v = self.values
        if len(v) < v.maxlen:
            return False
        return (max(v) - min(v)) <= max(self.abs_tol, self.rel_tol * abs(statistics.median(v)))

    @property
    def value(self) -> float | None:
        return statistics.median(self.values) if self.values else None


# ------------------------------------------------------------------ scale state machine
class ScaleModel:
    """Combines sensor frames, filtering, tare, calibration, locking and manual weight."""

    def __init__(self, calibration: Calibration | None = None):
        self.calibration = calibration or Calibration()
        self.sensor_enabled = False
        self.sensor_connected = False
        self.touches = 0
        self.raw: float | None = None                  # median-filtered raw pressure
        self.last_raw: float | None = None             # newest raw value (also without touch), display only
        self.detector = StableDetector()
        self._recent: deque[float] = deque(maxlen=5)   # median filter against spikes
        self.locked_g: float | None = None
        self.manual_g: float | None = None
        self.zeroed = False
        self.tare_g = 0.0                              # grams to subtract (container), trackpad only
        self.mode = "manual"                           # weight source chosen by the user

    # ---- input
    def feed(self, frame: dict) -> None:
        """One JSON frame from the helper."""
        if not frame.get("connected"):
            self.sensor_connected = False
            return
        self.sensor_connected = True
        self.touches = int(frame.get("touches", 0))
        raw = frame.get("raw_pressure")
        if not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return
        self.last_raw = float(raw)
        if self.touches == 0:                          # no capacitance contact: no valid pressure
            self._recent.clear()
            self.detector.reset()
            self.raw = None
            return
        self._recent.append(float(raw))
        self.raw = statistics.median(self._recent)
        self.detector.add(self.raw)

    def set_sensor_enabled(self, enabled: bool) -> None:
        self.sensor_enabled = enabled
        if not enabled:
            self.sensor_connected, self.raw, self.last_raw, self.touches = False, None, None, 0
            self._recent.clear()
            self.detector.reset()

    # ---- actions
    def tare(self) -> str:
        """Zero: finger resting alone sets the zero reading. Returns a message."""
        if self.raw is None:
            return "Rest a finger on the trackpad first (no contact detected)."
        if not self.detector.stable:
            return "Reading not stable yet. Keep the finger still and try again."
        self.calibration.zero_raw = self.raw
        self.zeroed = True
        return "Zero set."

    def set_container_tare(self) -> str:
        """Subtract the weight currently on the pad (e.g. an empty light container)."""
        g = self.sensor_grams(include_tare=False)
        if g is None:
            return "Calibrate and weigh the empty container first."
        self.tare_g = g
        return f"Container tare {g:.1f} g."

    def calibrate(self, pairs: list[tuple[float, float]]) -> str:
        self.calibration = Calibration.fit(self.calibration.zero_raw, pairs)
        return "Calibration stored."

    def reset_calibration(self) -> None:
        self.calibration, self.zeroed, self.tare_g = Calibration(), False, 0.0

    def lock(self) -> str:
        g = self.sensor_grams()
        if g is None or not self.detector.stable:
            return "Nothing stable to lock."
        self.locked_g, self.manual_g = max(0.0, g), None
        return f"Weight locked: {self.locked_g:.1f} g."

    def set_manual(self, grams: float) -> None:
        self.manual_g, self.locked_g = grams, None

    def clear_manual(self) -> None:
        """The typed value is being edited: the previously applied value is no longer valid."""
        self.manual_g = None

    def reset_weight(self) -> None:
        self.locked_g = self.manual_g = None
        self.tare_g = 0.0

    def set_mode(self, mode: str) -> bool:
        """Switch between 'manual' and 'trackpad'. A REAL change drops the manual and the locked
        weight (and the container tare), so no old value is priced. Calibration is kept."""
        if mode not in ("manual", "trackpad"):
            raise ValueError(f"unknown weight source {mode!r}")
        if mode == self.mode:
            return False
        self.mode = mode
        self.reset_weight()
        return True

    def display_state(self) -> str:
        """One of MANUAL / NO SENSOR / NO CONTACT / RAW / LIVE / LOCKED (see the module constants)."""
        if self.mode == "manual":
            return MANUAL_SET
        if self.locked_g is not None:
            return LOCKED
        if not (self.sensor_enabled and self.sensor_connected):
            return NO_SENSOR
        if self.touches == 0 or self.raw is None:
            return NO_CONTACT
        if self.live_grams() is None:
            return RAW                                 # uncalibrated: a raw number, never grams
        return LIVE

    # ---- readout
    def sensor_grams(self, include_tare: bool = True) -> float | None:
        if self.raw is None:
            return None
        g = self.calibration.to_grams(self.raw)
        return None if g is None else g - (self.tare_g if include_tare else 0.0)

    @property
    def source(self) -> str:
        if self.mode == "manual":
            return MANUAL if self.manual_g is not None else UNAVAILABLE
        if self.locked_g is not None:
            return TRACKPAD
        return TRACKPAD if (self.sensor_enabled and self.sensor_connected) else UNAVAILABLE

    @property
    def weight_g(self) -> float | None:
        """The weight used for pricing: the applied manual value in manual mode, the locked value
        in trackpad mode, else None (a live reading is never priced)."""
        return self.manual_g if self.mode == "manual" else self.locked_g

    def live_grams(self) -> float | None:
        g = self.sensor_grams()
        return None if g is None else max(0.0, g)

    def status(self) -> str:
        if self.mode == "manual":
            return "Manual input" if self.manual_g is not None else "Manual input - no weight applied"
        if self.locked_g is not None:
            return "Locked"
        if not self.sensor_enabled:
            return "Sensor off (manual input)"
        if not self.sensor_connected:
            return "Disconnected"
        if self.touches == 0:
            return "Waiting for touch"
        if not self.zeroed:
            return "Touch detected - press Command+T to zero"
        if not self.calibration.calibrated:
            return "Calibration required"
        return "Stable" if self.detector.stable else "Measuring"


# ------------------------------------------------------------------ helper process
def helper_binary_ready() -> bool:
    return HELPER_BINARY.exists() and HELPER_BINARY.stat().st_mtime >= HELPER_SOURCE.stat().st_mtime


def build_helper() -> str:
    """Compile the reviewed local Swift source with swiftc. Returns '' or an error message."""
    HELPER_BINARY.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["swiftc", "-O", str(HELPER_SOURCE), "-o", str(HELPER_BINARY)],
                           capture_output=True, text=True, timeout=240)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"swiftc unavailable: {e}"
    return "" if r.returncode == 0 else r.stderr[-400:]


class TrackpadReader:
    """Runs the helper as a subprocess and keeps the newest JSON frame. Only while started."""

    def __init__(self, on_frame):
        self.on_frame = on_frame
        self.proc: subprocess.Popen | None = None
        self.error = ""

    def start(self) -> bool:
        if self.proc and self.proc.poll() is None:
            return True
        if not helper_binary_ready():
            self.error = build_helper()
            if self.error:
                return False
        try:
            self.proc = subprocess.Popen([str(HELPER_BINARY)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            self.error = str(e)
            return False
        threading.Thread(target=self._read, daemon=True).start()
        return True

    def _read(self) -> None:
        proc = self.proc
        for line in proc.stdout:
            try:
                self.on_frame(json.loads(line))
            except ValueError:
                continue
        self.on_frame({"connected": False})

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
        if proc and proc.stdout:
            try:
                proc.stdout.close()
            except OSError:
                pass

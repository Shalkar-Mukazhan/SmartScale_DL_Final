# Experimental Trackpad Scale

**EXPERIMENTAL SCALE — NOT FOR COMMERCIAL MEASUREMENTS.** This feature is part of the
demonstration application, not of the scientific study. Always keep manual weight as a fallback.

## What was reviewed

* **TrackWeight** (KrishKrosh, MIT licence): README and approach. It reads the Force Touch
  pressure through the **private** `MultitouchSupport.framework` using a fork of
  **OpenMultitouchSupport** (Takuto Nakamura / Kyome22, MIT). Claims: macOS 13+, App Sandbox
  disabled, a finger must stay on the trackpad (pressure is only reported while capacitance is
  detected), and “the data is already in grams” (their own calibration against a kitchen scale).
  Metal objects can be mistaken for fingers.
* We did **not** copy or download any of their code or binaries. `demo/trackpad/TrackpadHelper.swift`
  is a short independent implementation of the same idea (idea attribution: TrackWeight and
  OpenMultitouchSupport, both MIT). If third-party source is ever copied, the MIT copyright
  notice must be added to the repository.

## Implementation

| Part | File |
|---|---|
| Native helper (Swift, compiled locally with `swiftc`, no downloads) | `demo/trackpad/TrackpadHelper.swift` |
| Python side: subprocess, JSON Lines, filtering, zero, calibration, stability | `demo/scale.py` |

The helper loads the private framework with `dlopen`, starts the built-in trackpad and prints
about 20 lines per second: `{"connected":true,"touches":1,"raw_pressure":123.4,"t":...}`.
It reports only the **number of touches and the sum of their pressure** (`zTotal`) — no
coordinates, no keyboard or other activity. It runs only while *Enable experimental trackpad
scale* is ticked, and stops when untick, window close, or when its stdin is closed.
It is compiled on first use into `demo/trackpad/build/` (git-ignored). Python never trusts it
for grams: **raw pressure is converted to grams only after calibration with a real reference
mass**; until then the display shows `raw …` and "Calibration required", never grams.

Status on this machine (MacBook Pro M4, macOS 15.5): the helper compiles, finds the trackpad
and streams frames (verified: `connected: true`, zero touches). Pressure with a finger and an
object, linearity and accuracy are **HARDWARE TEST REQUIRED**.

## Procedure

1. Tick *Enable experimental trackpad scale*.
2. Rest one finger lightly on the trackpad and keep it still. Status: "Zeroing sensor…".
3. Press **Zero / Tare** (⌘T). The finger-only reading becomes zero.
4. **Calibrate:** keep the finger, gently place a real object of known mass (e.g. a 100 g test
   weight; do not use a product's “typical” weight), wait for *Stable reading*, enter the true
   mass, *Add measurement*. Repeat with other masses if available, then *Apply calibration*.
   The fit is least squares through the zero point; it is stored in
   `demo/local/trackpad_calibration.json` (device-specific, git-ignored). *Reset calibration* deletes it
   from memory.
5. Weigh: keep the finger, place the small dry object, wait for *Stable reading* (the last 12
   median-filtered readings within max(1 raw unit, 2 %) — a heuristic, not metrology), press
   **Lock Weight** (⌘L). The locked value is used for pricing (source TRACKPAD).
6. A light container can be subtracted (container tare, `ScaleModel.set_container_tare`).

Use only light, dry, non-damaging objects; no liquids or wet produce on the trackpad. No safe
maximum load is claimed.

## Known limitations / blockers

* Uses a private Apple framework: it may change in any macOS update; no App Store use.
* The first launch may require permission prompts (e.g. Input Monitoring) depending on macOS.
* A finger must stay in contact; the finger's own pressure is part of the signal.
* Objects are not guaranteed to produce a linear reading; accuracy is unknown until verified
  with reference masses. Measured accuracy: **none verified yet**.
* If the sensor is unavailable the app shows `UNAVAILABLE`; manual weight (grams) always works,
  and a separately running TrackWeight app can be used as an external reading to type in.

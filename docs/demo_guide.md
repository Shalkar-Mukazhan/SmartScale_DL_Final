# SmartScale AI — Desktop Demo Guide

SmartScale AI is a local desktop demonstration of the research system (Tkinter + OpenCV + the
existing PyTorch inference code). It works offline, saves no camera photographs and uploads
nothing. It is **not** part of the scientific evaluation: it only *uses* the frozen models.

## Launch

```bash
.venv/bin/python -m demo.app                       # real models (weights/ + results/frozen/)
.venv/bin/python -m demo.app --preview             # no AI predictions
.venv/bin/python -m demo.app --selftest            # opens the window for 1 s and closes (smoke test)
```
Finder double-click: `Start_SmartScale.command` / `Preview_SmartScale.command` (they use the
project's `.venv`; they install and train nothing).

* The camera starts **only** when you press *Start Camera*.
* If the frozen evaluation or a checkpoint is missing, the header says so and the app runs
  without AI predictions. It never shows invented probabilities and it never trains.
* Close the window or press ⌘Q: the camera, the timers and the trackpad helper are released.

Requirements: Tkinter, `opencv-python`, `Pillow`, `pillow_heif` (see README for the author's
Tkinter setup on macOS). On first camera use macOS asks for camera permission for the terminal.

## Layout

The header shows the author and four status chips: Camera, Scale, Model (experiment and seed),
Device. The tabs are Checkout, Research, History and Settings. The window is light even when
macOS uses dark mode. Below the minimum size (1000×640) the page scrolls instead of squeezing
the controls.

## Checkout

**Left side: camera.**
* *Start/Stop Camera*, *Capture*, *Upload Image* (JPEG/PNG/HEIC), *Reset*.
* The badge on the image says **● LIVE**, **CAPTURED** or **UPLOADED**. The live preview is
  mirrored for comfort, but the captured image and the model input never are.
* The caption on the image says exactly what the model receives:
  * Single Product: the whole frame, with a green outline. It is letterboxed to 224×224 and
    normalised exactly as in the research.
  * Manual Regions: each yellow rectangle.
  * Automatic Multi-Product: each detected region, with its padding.

**Right side: three steps and the pinned actions.**
1. **Product (your selection).** The selected button is solid green. The AI result is a separate
   blue "▲ AI result" marker under a button, so the two are never confused. The selection is
   **never** given to the neural network. Changing it re-computes only the decision and the
   price; the prediction is reused.
2. **Weight.**
   * *Manual*: type grams and press *Apply Weight*. A decimal comma works (`12,5`). Empty input,
     0, negative numbers, NaN, infinity, `25%` and text are rejected. Editing an applied value
     withdraws it, and the total disappears until you press *Apply Weight* again.
   * *Trackpad* (experimental): the badge shows the sensor state.
     * NO SENSOR: the helper is not running.
     * NO CONTACT: rest one finger on the trackpad.
     * RAW: not zeroed or not calibrated. A raw number is shown, never grams.
     * LIVE: a reading in grams, not used for the price.
     * LOCKED: the weight used for the price, set with ⌘L.
   * Switching between Manual and Trackpad discards the previous manual or locked weight, the
     total and the confirmation. The device calibration is kept.
3. **Price.** The price per kg comes from `configs/prices.yaml`. These are DEMO placeholder prices,
   not store prices, and no tenge prices are invented.

The **total, the difference to the AI result, *Verify Product*, *New Transaction* and *Confirm
Transaction*** are pinned below the scroll area and are always visible. A difference that is not
zero but rounds to 0.00 is shown as `< 0.01 DEMO`.

**Bottom: AI result and decision.**

| Colour | Decision | Meaning shown to the customer |
|---|---|---|
| Green | APPROVED | the model agrees with the selection — a model estimate, not a guarantee |
| Red | PRODUCT MISMATCH | the model recognised another product — please check the product and the button (no accusation) |
| Amber | MANUAL REVIEW | low confidence or unreliable regions — a staff member checks |
| Orange | MIXED PRODUCTS | ≥ 2 different confident products — weigh them separately |
| Amber | NO PRODUCT DETECTED | no region found |
| Grey | WAITING FOR INPUT | image, product, weight or model missing |

Any change of image, model, mode, rectangle, detection setting or background removes the old
prediction, the model comparison and the confirmation (no stale results).

**Frame vs crop (Manual Regions, diagnostic).**
* It needs one captured or uploaded frame and **exactly one** rectangle.
* It runs the active model on the whole frame and on that rectangle, which is cut from the
  same, un-mirrored image in exact pixel coordinates.
* It shows both pictures side by side with the prediction, the raw and calibrated confidence and
  the top-3 classes.
* It changes no transaction, writes nothing to disk and is not a scientific result.

It was added after a webcam episode with E2 seed 123: two frames of one orange gave
"Banana 99.8%" and "Orange 99.5%".
* That episode is a demo observation and is **not** part of the test set; no labels were changed
  because of it.
* Checks done for it:
  * class order in the checkpoint = `data/splits/class_mapping.json`;
  * camera BGR → RGB conversion;
  * the same evaluation preprocessing as the research;
  * the selected product is not passed to the model.
* A plausible hypothesis, **not proven**: the models were trained on object crops, so a whole
  webcam frame with a small product is harder than a tight crop. There is no colour rule
  such as "orange colour means orange".

## Research

* **Model choice:** E1 SmallCNN, E2 ResNet-18 (default), E3 weighted ResNet-18. Each model uses
  its own checkpoint, frozen temperature and frozen threshold. The demo seed is the one with the
  best **validation** macro-F1, fixed in `results/frozen/demo_selection.json` before the test run.
* **Checks at load:** the SHA-256 of the checkpoint must match the evaluation freeze, and its class
  order must match the fixed mapping. A missing checkpoint is reported and no probabilities are
  shown.
* **What is shown:** run, seed, architecture, parameter count, input size, device, validation
  macro-F1, raw and calibrated confidence, temperature, threshold, latency, and the five
  calibrated class probabilities.
* **Threshold 0.00 (E2, E3):** the frozen validation rule accepted every image, so
  confidence-based rejection is disabled and low confidence never triggers Manual Review.
  The app says this explicitly; the threshold is never changed in the demo.
* **Compare All Models:** runs E1, E2 and E3 on **one** image. That is the whole frame, or the
  rectangle when exactly one rectangle is drawn in Manual Regions. The input is shown in the
  table. Confidence is the model's own estimate for this image; it is not accuracy.

## History

* One row per verification is added only by *Confirm Transaction*. Double clicks and redraws
  never add a second row.
* The empty state explains what to do.
* *Export CSV (no images)* writes a table to `demo/local/`, which is git-ignored.
* *New Transaction* clears the current image, selection, weight and result, and keeps the
  history.
* The history is not the research log; the differences are not real losses.

## Settings

* **Sensitivity** (Lab ΔE), **Minimum region size** (% of image) and **Crop padding** (% of box)
  show their current values and a short hint.
* *Split touching objects*, *Capture Empty Background* and *Clear Background* control the region
  detection.
* *Mirror the live preview* is a display option only.

## Limitations

* The study's test macro-F1 is about 0.71 for E2. The demo can be confidently wrong,
  especially with transparent bags, low light, hands, unusual angles and products outside
  the five classes.
* The temperature fitted on validation made test calibration worse (see README).
* Multi-product extraction is a heuristic on plain backgrounds, not an object detector.
* The trackpad scale is experimental and needs per-device calibration with a real reference mass.

## Manual hardware checks (cannot be automated here)

1. The real webcam: start, capture, stop.
2. The macOS camera permission dialog.
3. The trackpad helper on this Mac: the sensor states, zero, calibration with a known mass, lock.
4. ⌘Q and the window close button while the camera and the trackpad are running.
5. A visual check in light and dark macOS appearance on the real screen.

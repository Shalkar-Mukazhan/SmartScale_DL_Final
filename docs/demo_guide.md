# SmartScale AI — Desktop Demo Guide

SmartScale AI is a local desktop demonstration of the research system (Tkinter + OpenCV + the
existing PyTorch inference code). It works offline, saves no camera photographs and uploads
nothing. It is **not** part of the scientific evaluation; it only uses the frozen models.

## Launch

```bash
source .venv/bin/activate
python -m demo.app --preview     # now: no trained models; camera, weight, price, regions work
python -m demo.app               # after training + `python -m src.evaluate freeze`
```
Finder double-click: `Preview_SmartScale.command` or `Start_SmartScale.command`
(they use the project's `.venv`; they install and train nothing).
Without frozen models `python -m demo.app` explains the problem and continues in preview mode.

**Preview mode** (amber banner "PREVIEW MODE — MODELS NOT TRAINED"): no prediction is ever
shown, probability bars stay empty, verification is disabled. Camera, upload, weight, price,
region extraction and manual boxes still work.

Requirements: Tkinter (`_tkinter` module), `opencv-python`, `Pillow`, `pillow_heif` (already in
`.venv`). On first camera use macOS asks for camera permission for your terminal app
(System Settings > Privacy & Security > Camera).

## Using the Checkout tab

0. Layout: left = camera + recognition mode, right = Steps 1–4 (Step 4 buttons are always visible), bottom = detected product and decision. Technical details (probability bars, raw/calibrated confidence, threshold, temperature, latency, model choice, Compare All Models) are on the **Research** tab.
1. **Camera:** *Start Camera* (becomes *Stop Camera*; live preview, mirrored for comfort; the dashed rectangle only
   suggests where to put the product — the **whole frame** is analysed, exactly like in the
   research pipeline). *Capture* freezes the un-mirrored frame. *Reset Image* = retake.
   *Upload Image* opens JPEG/PNG/HEIC (iPhone) files. *Stop Camera* releases the camera.
2. **Product:** click Apple / Banana / Orange / Tomato / Cucumber. The selection is **never**
   given to the neural network; it is compared with the prediction afterwards.
3. **Weight (grams):** selector **Manual** (type grams, *Apply Weight*; source label **MANUAL**) or **Trackpad** (experimental scale with on-screen steps; source **TRACKPAD**). `UNAVAILABLE` = no weight yet.
   Invalid values (negative, text, NaN, infinity, empty) are rejected; 0 g cannot be verified.
4. **Model (Research tab):** E1 SmallCNN, E2 ResNet-18, E3 weighted ResNet-18. Each uses its own checkpoint,
   frozen temperature and frozen threshold (the seed with the best *validation* macro-F1,
   never chosen with test results).
5. **VERIFY PRODUCT** (captures the live frame first if the camera is live). **NEW TRANSACTION** clears image, product and weight. **Confirm Transaction** adds the
   result once to the session history.

Changing only the selected product re-evaluates the decision without re-running the model.
Changing image, model, mode, regions or detection settings discards the old prediction
(“Press Capture & Verify”) — no stale results.

### Decisions

| Colour | Status | Meaning |
|---|---|---|
| Green | APPROVED | selected product = prediction, confidence ≥ frozen threshold |
| Red | PRODUCT MISMATCH | confident prediction differs from the selection — please verify |
| Amber | MANUAL REVIEW | low confidence or unreliable regions — a staff member checks |
| Orange | MIXED PRODUCTS | ≥ 2 different confident products — separate and weigh individually |
| Amber | NO PRODUCT DETECTED | no region found |
| Gray | WAITING FOR INPUT | something is missing (image, product, weight, model) |

The application never accuses a customer and never changes a price. Prices come from
`configs/prices.yaml` (currently SIMULATED placeholders). To use real prices put the receipt
prices (per kg) and `currency: "KZT"` there — no code change (tenge is shown without decimals).
The “potential difference” is a model-based estimate: *possible underpayment* if the predicted
product is more expensive per kg than the selected one, *possible overpayment* otherwise.
Mixed products: no combined price is computed; weigh each product type separately.

## Recognition modes (experimental for multi-product)

* **Single Product:** the whole image is one classification.
* **Automatic Multi-Product:** OpenCV extracts regions (background colour from the image
  border, or a captured empty-background reference; Lab colour distance, morphology,
  connected components, minimum area, duplicate-box suppression, optional watershed split).
  Every region is cropped and classified **separately** by the same single-label model.
  Parameters are in the Settings tab. Needs a plain, contrasting surface.
* **Manual Region Selection:** drag with the mouse on the image to draw boxes, *Remove Last
  Region*, *Clear Regions*. Coordinates are converted exactly between canvas and image
  (letterbox aware); boxes smaller than 24 px are rejected.

Rules: one confident class (also several regions of the same class = SAME PRODUCT GROUP) →
normal verification; two confident different classes → MIXED PRODUCTS; any uncertain region
or unreliable segmentation → MANUAL REVIEW; no region → NO PRODUCT DETECTED. A failed
detection is never silently replaced by a whole-image classification.

**Limitations:** reflections on transparent bags, touching/overlapping objects, hands and
background objects create wrong regions; the five-class model will confidently misclassify
unknown objects; validation calibration may not transfer to extracted crops; one region does
not prove that only one product is present. This feature is **not** part of the five-class
smartphone Macro-F1.

## Research tab

Shows architecture, run, seed, trainable parameters, input size, device, frozen temperature
and threshold. *Compare All Models* runs E1, E2 and E3 on the **same** captured image with each
model's own frozen settings (prediction, raw/calibrated confidence, decision, latency).
Confidence is not a guarantee of correctness. No accuracy numbers are shown here.

## History tab

Session-only table (in memory) of confirmed demonstration transactions; counts of approved,
mismatch, manual-review and mixed-product results; *Clear History*; optional *Export CSV* to
`demo/local/` (git-ignored). It contains no photographs or personal data and is **not**
the research experiment log; potential differences are not real prevented losses.

## Keyboard shortcuts

`⌘T` (or `T`) zero/tare, `⌘L` (or `L`) lock weight. Prices are shown with the short label DEMO while `configs/prices.yaml` has `simulated: true`. The plain keys are ignored while typing
in a text field, so you do not have to click the trackpad while weighing.

## Closing

Close the window (or ⌘Q): the camera and the trackpad helper are released automatically.

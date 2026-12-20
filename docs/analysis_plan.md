# Analysis Plan (pre-registered before any training)

Written on 2026-12-20, **before** any model was trained and **before** the smartphone
test photographs were collected. Changes after this date must be listed in the change
log at the end with a reason.

## Research question

Can image classifiers trained on public web photographs (Open Images crops) recognise
five fresh products (apple, banana, orange, tomato, cucumber) in smartphone photographs
taken under realistic self-checkout conditions, and can confidence-based verification
(APPROVED / PRODUCT_MISMATCH / MANUAL_REVIEW) reduce simulated losses caused by
misrecognition?

## Hypotheses

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Pretrained ResNet-18 (E2) achieves higher smartphone-test macro-F1 than the CNN trained from scratch (E1). | Paired bootstrap of the seed-averaged difference E2 − E1 on the same test photos; 95 % CI excluding 0 supports H1. |
| H2 | Both models lose performance from web validation to smartphone test (domain shift). | Domain drop = val macro-F1 − test macro-F1 per model, independent bootstrap CI; CI above 0 supports H2. |
| H3 | Low lighting and transparent packaging reduce accuracy compared with normal lighting / no packaging. | Descriptive per-condition metrics with bootstrap CIs; no formal significance claim (few objects per condition). |
| H4 | Uncalibrated softmax confidences are over-confident on the smartphone test; temperature scaling fitted on validation reduces validation ECE but may not fully transfer to the test domain. | ECE and NLL before/after scaling on validation and test. |
| H5 | A confidence threshold chosen on validation increases accuracy of accepted predictions on the test set at the price of lower coverage. | Selective accuracy vs. full accuracy, coverage, on the test set. |
| H6 (supplementary) | Class-weighted loss (E3) changes cucumber recall relative to E2; the direction and its effect on calibration are open. | Per-class recall/precision and ECE, E3 vs. E2. **No directional prediction.** |

## Primary and secondary outcomes

* **Primary metric:** macro-F1 on the smartphone test set (fixed 5-class label space).
* **Primary comparison:** E2 vs. E1 (seed-averaged; per-seed results also reported).
* Secondary: accuracy, per-class precision/recall/F1, confusion matrices, domain drop,
  NLL, ECE (10 bins), coverage, selective accuracy, abstention rate, simulated losses.

## Fixed decisions (cannot be changed after seeing test results)

* Data: the frozen train/val split (1023 / 256), `data/splits/splits.csv`.
* Preprocessing: letterbox 224 × 224, ImageNet normalization, identical for all models.
* Experiments E1–E3, seeds 42, 123, 2026, hyperparameters in `configs/*.yaml`.
* Model selection: checkpoint with the highest validation macro-F1 per run.
* Temperature: fitted on validation logits per run.
* Threshold rule (validation only): highest coverage with selective accuracy ≥ 0.90 and
  ≥ 30 accepted validation images; fallback 0.80 if unattainable.
* Bootstrap: 10,000 iterations, seed 2026, 95 % percentile intervals.
* Prices: `configs/prices.yaml` (simulated; real receipt prices may be entered before
  the test evaluation, never adapted to results).

## What is NOT allowed

* Using smartphone test photos for training, model selection, early stopping,
  temperature fitting, threshold selection, augmentation design or price setting.
* Re-running the test evaluation with changed settings and reporting the better result.
  If a bug forces a re-run, both runs and the reason are reported.

## Revised smartphone test design (2026-12-20)

Decided on 2026-12-20, **after inspecting the 264 collected photographs and before any training,
temperature fitting, threshold selection or model evaluation** (no model has been run on them).

Reason: the photos were taken in blocks (class x condition), not as matched A-D quadruplets of each
physical object, and many show several instances of one class in a bag, which is a realistic
self-checkout case. The instructor requires at least 200 own photographs over all classes; the
"one physical instance per photo" and "every object in A, B, C and D" rules were our own choices.

* **Primary test set = single-label classification.** A photo may show one or several instances of
  ONE class. Metadata `composition` = `single_instance` / `multiple_same_class` (+ object count where
  identifiable), kept for a supplementary breakdown.
* **Mixed classes** (e.g. apple + tomato) form a separate stress test, outside the primary metrics.
* **Inclusion** needs: author-confirmed label, decodable JPEG, no exact duplicate, no overlap with
  train/val, no readable private document, an identifiable fresh whole product (cut, bitten or peeled
  products are excluded by the task definition). Low light, mild blur, packaging and partial
  visibility are NOT reasons to exclude.
* **Lighting / packaging are supplementary.** `lighting = unknown` and `packaging = other/unknown` are
  allowed; such photos stay in the overall metrics and are left out only of condition-specific
  summaries. Every analysis reports its own n.
* **Conditions.** Per-condition results are descriptive and confounded with object identity,
  background, angle and composition; no causal claim. Paired condition comparisons (object bootstrap)
  are run only on genuine matched series (`series_id` with A, B, C and D of one object); if none exist
  they are reported as not performed.
* **Objects.** `object_id` is the physical product or `unknown`; identities are never invented. The
  object-level (cluster) bootstrap is run only if every photo has a known object; otherwise it is
  reported as not performed. The instructor-required paired bootstrap over the same smartphone images
  (E2 vs E1) is unchanged.
* Balanced A-D cells (10 per class and condition) are no longer an inclusion requirement.
  The minimum of 200 photographs and all five classes remain mandatory.

## Change log

- 2026-12-20: initial version.
- 2026-12-20 (evening, before any training): revised smartphone test design (section above), after the
  visual audit of the collected photographs; validator, export and evaluation code updated accordingly.

# Evaluation Protocol

Code: `src/evaluate.py`, `src/metrics.py`, `src/calibration.py`, `src/selective.py`,
`src/bootstrap.py`, `src/business.py`; settings in `configs/evaluation.yaml`,
prices in `configs/prices.yaml`. **Status: implemented, not executed.**

## 1. Test-set protection (before training)

The smartphone test set must be complete, validated, frozen and publicly committed
**before** training starts. Photo workflow: `docs/capture_protocol.md`.

### One validator (`src/testset.py`)

`validate_manifest()` is the only rule set. It is used by the export
(`scripts/prepare_phone_test.py export`), by `scripts/validate_phone_test.py`, before
`FREEZE.json` is written (`freeze_test_set`), by the training preflight and again before
the final inference (`validate_frozen_test_set`). Problems are collected (all of them,
with image ids) and raised as `TestSetError`, never with `assert`. Rules:

* at least 200 photographs (more allowed), all 5 classes present;
* unique `image_id`, `file_path`, `sha256`; required metadata non-empty;
* `lighting ∈ {normal, low}`, `packaging ∈ {none, transparent}`;
* `object_id` like `apple_01`, one product per object, and every object photographed in
  all four conditions A (normal/none), B (normal/transparent), C (low/none), D (low/transparent);
* paths only `data/test_public/images/<true_label>/<file>.jpg`: absolute paths, `..`,
  other folders, a wrong class folder and symlinks pointing outside are rejected;
* every file exists, decodes as a real JPEG and converts to RGB;
* no image file in the folder that is not listed; no byte-identical copy of any
  training/validation image (`file_sha256`/`raw_sha256` of `splits.csv`);
* after the freeze: manifest SHA-256 and every image SHA-256 must equal `FREEZE.json`.

If validation fails, nothing is written: no `FREEZE.json`, the manifest stays unchanged.

### Freeze and publication

```bash
python scripts/validate_phone_test.py          # must say PASSED
python scripts/freeze_test_set.py               # hashes + FREEZE.json (refuses if invalid or already frozen)
git add data/test_public && git commit -m "Freeze smartphone test set" && git push
git rev-parse HEAD                              # full 40-character hash
```
Put the full hash and `owner/repo` into `configs/test_freeze.yaml` (`freeze_commit`,
`github_repo`), commit that separately, then `python -m src.preflight` must print PASS.

### What the preflight checks (`src/preflight.py`)

1. the frozen test set is valid (validator above + hashes);
2. `freeze_commit` is a full SHA and `github_repo` is `owner/repo`;
3. the project folder is the top level of a git repository whose `origin` points to that
   GitHub repository;
4. the commit exists and contains the manifest, `FREEZE.json` and every listed image;
5. nothing under `data/test_public` changed since that commit, and there are no
   untracked files there;
6. the commit is contained in a branch that exists on the remote **now**
   (`git ls-remote --heads origin` + `git merge-base --is-ancestor`, not a stale local
   `branch -r` list);
7. the commit is publicly visible: unauthenticated `GET
   https://api.github.com/repos/<owner>/<repo>/commits/<sha>` answers 200.

Without internet the last two checks fail honestly ("publication cannot be
confirmed") and training stays blocked. Offline evaluation of saved predictions,
the report and `src/inference.py` do not need the network.

Training (`src/train.py`) runs the preflight before anything is moved or written.

## 2. Freeze of evaluation settings (after training, validation only)

`python -m src.evaluate freeze`. The experiment list has one source:
`experiments:` in `configs/evaluation.yaml` (E1, E2, E3 × 3 seeds = 9 runs; E3 is never
dropped silently). Before anything is fitted, every run must have: status completed,
a planned seed, a checkpoint that loads with the safe loader (`weights_only=True`) and the
correct class mapping, a checkpoint/config identical to the config file, and
`val_predictions.csv` with exactly the validation image ids and labels of `splits.csv`.
Then per run: one temperature (validation logits), one threshold (calibrated validation
confidences), checkpoint SHA-256 and the test manifest SHA-256 are written atomically to
`results/frozen/evaluation_freeze.json` (never overwritten), and
`results/predictions/val_<run_id>.csv` is exported.

## 3. Final smartphone test (once, deliberate)

`python -m src.evaluate test --i-confirm-final-evaluation`. Before the first image:
all checkpoints exist, match their frozen hashes and load safely; temperatures/thresholds
are valid; the frozen test set passes the validator; the manifest is the one recorded at
the evaluation freeze. Then each run writes `test_<run_id>.csv` atomically (temporary
file + rename). Existing files are never overwritten; after an interruption
`--resume-missing` computes only the runs without a file.

## 4. Report from saved predictions

`python -m src.evaluate report` reads only prediction CSVs (`image_id` as text) and first
checks: expected files for all frozen runs and no extra ones, seed/experiment, frozen
temperature/threshold, unique ids, consistent `true_label`/`true_id`, identical image sets
across runs, ids/labels/row count equal to the manifest. Any inconsistency stops the report.

Outputs (PNG 300 DPI + CSV with the numbers behind each figure):

| Folder | Content |
|---|---|
| `results/tables/evaluation/` | `{validation,test}_metrics_per_run.csv`, `_mean_std.csv` (mean + sample SD over seeds), `validation_vs_test.csv` (domain drop in pp), `{split}_confusion_<E>.csv`, `{split}_calibration_bins_<E>.csv` (before/after), `{split}_coverage_accuracy_curves.csv`, `bootstrap_results.csv` (pp), `test_conditions_per_run.csv`, `test_conditions_mean_std.csv`, `test_condition_effects_object_bootstrap.csv`, `business_SIMULATED_per_run.csv`, `business_SIMULATED_mean_std.csv` |
| `results/figures/evaluation/` | confusion matrices (counts + row-normalised), reliability before/after side by side, confidence histograms (correct vs wrong), selective prediction (coverage–accuracy, threshold–coverage, threshold–accuracy, frozen threshold marked), condition A–D bars, training curves (best epoch *, last epoch x) |
| `results/error_gallery/` | `unique_errors.csv`, `error_interpretation_template.csv` (to fill by hand), `errors_per_run.csv`, galleries per suggested category |
| `results/predictions/` | `val_<run_id>.csv`, `test_<run_id>.csv` |

Prediction file columns: `image_id, experiment_id, model, seed, true_label, true_id,
predicted_label, predicted_id, logit_<class>×5, prob_raw_<class>×5, prob_cal_<class>×5,
raw_confidence, calibrated_confidence, temperature, threshold, accepted`, plus
`object_id, lighting, packaging, background, angle, condition` for the test set.

Temperature scaling divides all logits by one positive number, so the predicted class
cannot change; the report counts `calibration_changed_predictions` (must be 0).

## Metrics

**Classification** (fixed label space 0–4; a class absent from a sample still counts):
accuracy; per class precision `TP/(TP+FP)`, recall `TP/(TP+FN)`,
F1 `2PR/(P+R) = 2TP/(2TP+FP+FN)`; macro-F1 = mean of the 5 F1 values; confusion matrix
(rows true, columns predicted). Across seeds: mean and sample SD (n = 3).

**Domain drop** = macro-F1(validation) − macro-F1(smartphone test), reported in
percentage points (pp).

**Calibration.** Softmax `p_k = e^{z_k/T} / Σ_j e^{z_j/T}`; confidence = max_k p_k.
NLL = `−(1/N) Σ log p_{i,y_i}`. ECE with 10 equal-width bins B_m = ((m−1)/10, m/10]:

$$\mathrm{ECE} = \sum_{m=1}^{10} \frac{|B_m|}{N}\,\bigl|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\bigr|$$

empty bins contribute 0. Temperature scaling: `T* = argmin_{T>0} NLL_val(softmax(z/T))`,
searched over log T (bounded, T ∈ [0.05, 20]); predictions (argmax) are unchanged.
Reported before and after scaling. **T is never fitted on test data.** Reliability
diagrams: accuracy per bin vs. the diagonal.

**Selective prediction.** Accept if calibrated confidence ≥ τ. Coverage = accepted/N,
selective accuracy = correct accepted / accepted (undefined if nothing accepted),
abstention = 1 − coverage; coverage–accuracy curve over τ = 0.00 … 1.00.
Threshold rule (validation only): among τ ∈ {0.00, 0.01, …, 0.99} with selective
accuracy ≥ 0.90 and ≥ 30 accepted validation images, take the highest coverage
(ties → lower τ). If none qualifies: report "target not achieved", use τ = 0.80
descriptively.

## Bootstrap (10,000 iterations, seed 2026, 95 % percentile CI)

| Analysis | Resampling | Statistic |
|---|---|---|
| Primary E2 vs E1 | test photos with replacement; **same indices for both models and all seeds** in an iteration | mean over seeds of [F1(E2, s) − F1(E1, s)] |
| Domain drop | validation and test resampled **independently** | mean over seeds of [F1_val − F1_test] |
| Cluster (supplementary) | physical objects (`object_id`) with replacement, all their photos kept | as primary |

Per-seed observed values are reported separately. **What the interval measures:** the
variability of the statistic caused by the particular sample of evaluation photos (or
objects) for the fixed trained models. It does not cover training randomness beyond the
three averaged seeds, other cameras, stores or products.

## Condition analysis (supplementary, descriptive)

Per run and condition A–D: number of photos and objects, accuracy, macro-F1,
misclassification rate, mean calibrated confidence, manual-review rate; then mean ± SD
over seeds. Condition effects (B−A packaging, C−A low light, D−A both) use an
**object-level bootstrap** (`condition_difference_bootstrap`): the same physical objects
are resampled for all seeds with all their photos, in percentage points. With about
10 objects per class these intervals are wide; they are not causal claims.

## Business simulation (SIMULATED)

Decision (selected product s, predicted p, **calibrated** confidence c, the run's frozen
threshold τ): invalid product name → error; c missing/NaN/inf/outside [0, 1] →
MANUAL_REVIEW; `c < τ → MANUAL_REVIEW`; `c = τ` is accepted; else `p = s → APPROVED`,
otherwise `PRODUCT_MISMATCH`. The price is never changed automatically.

Pipeline: `build_prediction_frame → build_scenarios → simulate_transactions → summarize →
summarize_over_seeds`. Per test photo: one honest purchase and four hypothetical
substitutions (selected = each other product). Weights must be positive and finite.

| Output | Meaning |
|---|---|
| potential price difference | `(price(p) − price(s))·weight` for mismatches (model-based, what a store would see) |
| simulated underpayment | `max(0, price(true) − price(s))·weight` when APPROVED (the model was fooled) |
| simulated prevented loss | the same amount when not approved |
| underpayment without verification | baseline: every purchase approved |
| approval / mismatch / manual review rate | share of decisions |
| false alarm rate | honest purchases that are not approved |

**Assumption:** a manual review always resolves the case correctly (the cashier sees the
real product), so every not-approved substitution counts as prevented. Real staff make
mistakes and cost time; this is not modelled. Seeds are summarised per run and then
averaged; they are never added together as extra purchases. Prices in
`configs/prices.yaml` are placeholders (EXAMPLE_UNITS) until real receipt prices in KZT
are entered; every column and file name says SIMULATED.

## Failure gallery

`failure_gallery()` collects genuine misclassifications of all test runs, keeps each
**photo once** (the most confident wrong prediction is shown, `runs_wrong` lists every run
that missed it) and reports the honest number of unique error photos (target ≥ 12; if
fewer exist, the README in the folder says so — nothing is invented). Each photo gets a
*suggested* category from metadata only (similar appearance, low lighting, transparent
packaging, both, other); the author confirms or corrects it in
`error_interpretation_template.csv` after looking at the images.

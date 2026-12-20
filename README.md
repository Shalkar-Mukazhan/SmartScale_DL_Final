# Reliable Product Recognition for Self-Checkout Systems Under Real-World Domain Shift: Confidence Calibration and Loss Prevention

DSSC5113 Deep Learning — individual final project.

Can image classifiers trained on public web photos recognise fresh produce
(apple, banana, orange, tomato, cucumber) in smartphone photos taken in realistic
self-checkout conditions? Can confidence-based verification (APPROVED / PRODUCT MISMATCH /
MANUAL REVIEW) reduce potential losses?

## Repository layout

| Path | Content | In Git |
|---|---|---|
| `configs/` | `data.yaml` (data pipeline), `cnn_baseline.yaml`, `resnet18.yaml`, `resnet18_weighted.yaml` (experiments E1–E3), `evaluation.yaml`, `prices.yaml` (simulated), `test_freeze.yaml` | yes |
| `scripts/` | data pipeline (`prepare_data`, `download_images`, `quality_control`, `review_history`, `sheets`, `deduplicate`, `create_splits`, `dataset_report`) | yes |
| `src/` | `data`, `models`, `train`, `metrics`, `evaluate`, `calibration`, `selective`, `bootstrap`, `business`, `preflight`, `utils` | yes |
| `tests/` | software unit tests on synthetic data (`python -m unittest discover -s tests -t .`) | yes |
| `demo/` | optional desktop demo (Tkinter + OpenCV); `demo/local/` (calibration, exports) is git-ignored | yes |
| `docs/` | data sources, QC rubric v2, pilot report, preparation log, label noise, class imbalance | yes |
| `data/splits/` | candidates, reviews, duplicates, groups, splits, manifest, class mapping | yes |
| `data/test_public/` | anonymised smartphone test set (frozen before training) | yes |
| `data/stress_test/` | optional mixed-product photos | yes |
| `data/raw/`, `data/processed/` | downloaded photos and crops (rebuilt by scripts) | **no** |
| `data/private/` | original iPhone photos with EXIF/GPS | **no** |
| `results/` | tables, figures, run logs, saved predictions, frozen evaluation settings | yes |
| `results/figures/{contact_sheets,final_review,label_noise_examples,dataset_samples}/` | review galleries with third-party photos | **no** (local only) |
| `weights/` | model weights ([GitHub release v1.0-weights](https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/tag/v1.0-weights)) | **no** |

## Environment

Python 3.12.15 (arm64), macOS 15.5, Apple M4, PyTorch MPS.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The core (data, training, evaluation, command-line inference) needs only `requirements.txt`. It runs
on macOS, Linux or Windows; CPU only is enough for inference (`--device cpu`). It does not use
Tkinter, the camera, the trackpad or any macOS-specific API, and it never downloads weights at
inference time. All paths are relative to the project root. The `.venv` folder is not published:
create your own.

**Inference on a new photo** (download [SmartScale_weights.zip](https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/download/v1.0-weights/SmartScale_weights.zip) and unzip it in the project root; details in `weights/README.md`):

```bash
python -m src.inference --checkpoint weights/E2_resnet18_seed123.pt --image my_photo.jpg --device cpu
```

The frozen temperature and threshold are used when `results/frozen/evaluation_freeze.json` lists
that checkpoint; otherwise the output says `"calibrated_with_frozen_temperature": false`.
Training E2/E3 downloads the torchvision ImageNet ResNet-18 weights once (to `~/.cache/torch`).

## Data

Training/validation images: Google Open Images V7 (CC BY 2.0 images, CC BY 4.0 annotations),
see `docs/data_sources.md`. Preparation steps and current status: `docs/dataset_preparation.md`.

Phase 4 (data QC and split) is complete:

| | apple | banana | orange | tomato | cucumber | total |
|---|---|---|---|---|---|---|
| train | 240 | 240 | 221 | 240 | 82 | 1023 |
| validation | 60 | 60 | 55 | 60 | 21 | 256 |

Strategy D (cap 300 per class, cucumber uses all 103 eligible images), group-aware
stratified 80/20 split (seed 42). QC rubric: `docs/qc_rubric.md`; label noise:
`docs/label_noise_analysis.md`; imbalance and class weights: `docs/class_imbalance.md`.
All visual decisions are AI-assisted (`data/splits/review_history.csv`).

Phase 5 (exploratory data analysis): `notebooks/01_Exploratory_Data_Analysis.ipynb`
(kernel "Python 3.12 (Final_DL)"; figures in `results/figures/eda/`, tables in
`results/tables/eda/`). Re-run from the repository root:

```bash
source .venv/bin/activate
python -m ipykernel install --user --name final_dl --display-name "Python 3.12 (Final_DL)"   # once
jupyter nbconvert --to notebook --execute --inplace notebooks/01_Exploratory_Data_Analysis.ipynb
python scripts/human_audit.py        # 100-image human audit sample (does not overwrite filled decisions)
```
Test data: our own smartphone photographs only.

## Smartphone test set (frozen before training)

225 photographs taken by the author with an iPhone in a home setting, five classes
(apple 49, banana 43, orange 44, tomato 48, cucumber 41), plus a separate 17-photo
mixed-product stress test (not used for the main metrics). Photos are anonymised JPEGs
(no EXIF/GPS, max side 1600 px). Labels: `data/test_public/test_manifest.csv`.

| column | meaning | example |
|---|---|---|
| `true_label` | the one product class in the photo | `apple` |
| `composition` | one item, or several items of the SAME class | `single_instance`, `multiple_same_class` |
| `lighting` | `normal`, `low` or `unknown` | `normal` |
| `packaging` | `none`, `transparent` bag, `other` container, `unknown` | `transparent` |
| `background`, `angle` | descriptive scene metadata | `light_table`, `top` |
| `object_id`, `series_id` | physical object identity (unknown here, so no object-level bootstrap) | `unknown`, empty |
| `human_confirmed` | the author's confirmation exported from the review page | `true` |

Example rows: `apple_001` = one apple, normal light, no bag (condition A);
`apple_008` = several apples in a transparent bag (B). Stress test example:
`mixed_01` = `apple;tomato`, 2 products (`data/stress_test/stress_manifest.csv`).

**Freeze history.**
1. [`884fbfb`](https://github.com/Shalkar-Mukazhan/smartscale-ai/commit/884fbfbdffe49629b61ca2ace971478d9d6b6c6d)
   (2026-12-20 21:35 +05): test photos, manifest, `FREEZE.json` and `docs/analysis_plan.md`, before any training.
2. `76d0503`: training/evaluation code; `configs/test_freeze.yaml` points to the freeze commit;
   `python -m src.preflight` passed before training.
3. `9122e33`: the real runs and the single final test evaluation.

## Results (real runs, 3 seeds each, mean ± SD)

All numbers below are copied from `results/tables/evaluation/` and can be regenerated from the
saved predictions with `python -m src.evaluate report`.

| Experiment | Validation macro-F1 | Test macro-F1 | Test accuracy | Domain drop, pp [95% CI] |
|---|---|---|---|---|
| E1 SmallCNN (scratch) | 0.743 ± 0.020 | 0.312 ± 0.046 | 0.361 ± 0.038 | 43.0 [35.7, 50.1] |
| E2 ResNet-18 (ImageNet, fine-tuned) | 0.983 ± 0.007 | 0.708 ± 0.031 | 0.704 ± 0.035 | 27.5 [22.4, 33.2] |
| E3 ResNet-18, weighted CE | 0.981 ± 0.004 | 0.706 ± 0.041 | 0.702 ± 0.035 | 27.5 [22.9, 32.6] |

* Primary comparison E2 − E1 on the same test photos: +39.6 pp macro-F1, paired bootstrap 95% CI
  [32.9, 46.2]. The object-level (cluster) bootstrap was **not performed** (object identity unknown).
* Calibration (temperature fitted on validation only) made test calibration **worse**: ECE
  E2 0.122 → 0.188, E3 0.134 → 0.181, E1 0.139 → 0.146 (10 bins); NLL also increased.
* Selective prediction: the frozen validation rule gives threshold 0.00 for E2/E3, so the
  coverage is 100% and nothing goes to manual review (selective accuracy = accuracy).
  E1: threshold 0.77, coverage 6%.
* Descriptive breakdowns (not causal): `test_metadata_breakdown_mean_std.csv` (lighting, packaging,
  single vs several items of one class) and `test_conditions_mean_std.csv` (A–D).

| Output | File |
|---|---|
| per-run and mean ± SD metrics, per-class precision/recall/F1 | `results/tables/evaluation/test_metrics_*.csv`, `validation_metrics_*.csv` |
| confusion matrices | `results/figures/evaluation/test_confusion_E*.png` |
| reliability diagrams, ECE bins | `results/figures/evaluation/test_reliability_E*.png`, `test_calibration_bins_E*.csv` |
| coverage vs accuracy | `results/figures/evaluation/test_selective.png`, `test_coverage_accuracy_curves.csv` |
| bootstrap intervals | `results/tables/evaluation/bootstrap_results.csv` |
| training curves, experiment log | `results/figures/evaluation/training_curves_E*.png`, `results/runs/experiment_log.csv` |
| frozen temperatures, thresholds, checkpoint SHA-256 | `results/frozen/evaluation_freeze.json`, `results/frozen/demo_selection.json` |
| failure gallery (194 unique misclassified photos, grouped) | `results/error_gallery/` |
| simulated business metrics (placeholder prices) | `results/tables/evaluation/business_SIMULATED_*.csv` |

The error-gallery groups (similar appearance, transparent packaging, low lighting, …) are
**hypotheses derived from metadata**, not confirmed causes; `error_interpretation_template.csv`
is for the author's own review and is left empty on purpose.

## Reproducing

```bash
python scripts/run_experiments.py --dry-run      # plan and preflight status
python scripts/run_experiments.py                # 9 runs: E1/E2 pairs by seed first, then E3; resumable
python -m src.evaluate freeze                    # temperatures + thresholds from validation (once)
python -m src.evaluate test --i-confirm-final-evaluation   # the single final test run (already done)
python -m src.evaluate report                    # all tables/figures from saved predictions
python -m unittest discover -s tests -t .        # software tests (synthetic data only)
```

Documentation: `docs/model_architecture.md`, `docs/training_protocol.md`, `docs/evaluation_protocol.md`,
`docs/capture_protocol.md`, `docs/phone_photo_review.md`, `docs/analysis_plan.md`,
`docs/code_walkthrough.md`, `docs/github_publication_checklist.md`.

**Weights.** The nine checkpoints (`weights/*.pt`, 1.6 MB for E1, 45 MB for E2/E3) are not stored in
Git; they are published in the release [v1.0-weights](https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/tag/v1.0-weights):
[SmartScale_weights.zip](https://github.com/Shalkar-Mukazhan/SmartScale_DL_Final/releases/download/v1.0-weights/SmartScale_weights.zip) (SHA-256 `5cdd195d5507b233fb370f58e0ba8463b0f39339835a555621602dfc8c4dd030`).
Unzip it in the project root, check the hashes with `shasum -a 256 -c weights/SHA256SUMS.txt`
(they equal `checkpoint_sha256` in `results/frozen/evaluation_freeze.json`), then run on a new photo:
`python -m src.inference --checkpoint weights/E2_resnet18_seed123.pt --image photo.jpg --device cpu`.
Details: `weights/README.md`.

## Use of AI tools

* **Claude AI (Anthropic)** wrote most of the code, documentation and tests under the author's
  direction.
* **ChatGPT (OpenAI)** gave an AI second opinion on training-data contact sheets
  (`reviewer=chatgpt_ai_via_author`), produced the browser review page the author used to
  confirm the smartphone labels, and reviewed exported code archives.
* **The author** designed the study, took the photographs, and made the label decisions recorded
  in the test manifest (`human_confirmed`). AI suggestions were never treated as ground truth.

## SmartScale AI desktop demo (experimental, separate from the study)

```bash
.venv/bin/python -m demo.app             # real frozen models (E2 ResNet-18 seed 123 by default)
.venv/bin/python -m demo.app --preview   # without AI predictions
```
Guide, comparisons and limitations: `docs/demo_guide.md`; trackpad scale: `docs/trackpad_integration.md`.
Finder launchers: `Preview_SmartScale.command`, `Start_SmartScale.command`.
The demo is **optional** and not needed to reproduce the study. It needs Tkinter (Tk 8.6+ or 9) and
`opencv-python` (already in `requirements.txt`).

* **Python from python.org or conda:** Tkinter is already included.
* **Homebrew Python:** run `brew install python-tk@3.12`.
* **The author's Mac (Homebrew Python 3.12.15):** `python-tk` could not be installed without
  upgrading Python. The author installed `tcl-tk` with Homebrew, copied `_tkinter.cpython-312-darwin.so`
  from the python-tk bottle into `.venv/lib/python3.12/site-packages/`, repointed it with
  `install_name_tool` to `/opt/homebrew`, and signed it ad hoc with `codesign`. This is a local
  workaround and must be repeated if the `.venv` is recreated.

Check Tkinter with `python -c "import tkinter; tkinter.Tk().destroy()"`.

* **Camera:** needs the macOS camera permission for the terminal.
* **Trackpad scale (`demo/trackpad/`):** macOS only and experimental. It uses the private
  MultitouchSupport framework through a Swift helper that is compiled locally with `swiftc`
  (Xcode Command Line Tools). It is never used by the core.

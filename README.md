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
| `docs/` | data sources, QC rubric v2, pilot report, preparation log, label noise, class imbalance | yes |
| `data/splits/` | candidates, reviews, duplicates, groups, splits, manifest, class mapping | yes |
| `data/test_public/` | anonymised smartphone test set (frozen before training) | yes |
| `data/stress_test/` | optional mixed-product photos | yes |
| `data/raw/`, `data/processed/` | downloaded photos and crops (rebuilt by scripts) | **no** |
| `data/private/` | original iPhone photos with EXIF/GPS | **no** |
| `results/` | tables and charts (later predictions and logs) | yes |
| `results/figures/{contact_sheets,final_review,label_noise_examples,dataset_samples}/` | review galleries with third-party photos | **no** (local only) |
| `weights/` | model weights (external links only) | **no** |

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

**Inference on a new photo** (weights from the link in `weights/README.md`, put into `weights/`):

```bash
python -m src.inference --checkpoint weights/E2_resnet18_seed42.pt --image my_photo.jpg --device cpu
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

## Phases 6–8.1: models, training and evaluation framework (implemented, not executed)

* Architectures: `docs/model_architecture.md` (SmallCNN 390,181 parameters; ResNet-18 11,179,077).
* Training protocol, experiment log, exit codes: `docs/training_protocol.md`.
* Test-set validator, GitHub preflight, evaluation outputs, simulated business rule: `docs/evaluation_protocol.md`.
* iPhone photo workflow (import, labelling, anonymised export): `docs/capture_protocol.md`.
* Before making the repository public: `docs/github_publication_checklist.md`.
* Line-by-line guide for the defence: `docs/code_walkthrough.md`.
* Hypotheses fixed before training: `docs/analysis_plan.md`.

Training is **blocked** until the smartphone test set is frozen and publicly committed
(`python -m src.preflight`). Then:

```bash
python scripts/run_experiments.py --dry-run      # plan and preflight status
python scripts/run_experiments.py                # 9 runs: E1/E2 pairs by seed first, then E3; resumable,
                                                 # prints the remaining time measured from real epochs
python -m src.evaluate freeze                    # temperatures + thresholds from validation
python -m src.evaluate test --i-confirm-final-evaluation   # once, deliberately
python -m src.evaluate report                    # all tables/figures from saved predictions
python -m src.inference --run-id E2_resnet18_seed42 --image photo.jpg --selected banana   # offline
python -m unittest discover -s tests -t . -v     # software tests (synthetic data only)
```

## Phase 9: SmartScale AI desktop demo (experimental, separate from the study)

`python -m demo.app --preview` (works without trained models) or `python -m demo.app` (frozen
models). Guide: `docs/demo_guide.md`; trackpad scale: `docs/trackpad_integration.md`.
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

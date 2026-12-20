# Dataset Preparation (Phases 3B–4)

Status on 2026-12-19: **stopped before the train/validation split.** The cucumber class
cannot reach the minimum of 300 accepted images from Open Images (see "Current state").

## Pipeline

```
prepare_data.py      metadata -> candidates.csv (4,721 photos) -> pilot sample (frozen)
download_images.py   CVDF download (parallel, retries, resume, MD5 = ETag, Pillow verify)
quality_control.py   orientation check -> crop + technical QC -> contact sheets
                     -> visual review records -> pilot report -> merge
deduplicate.py       SHA-256 + pHash -> candidate pairs -> visual decision -> groups
create_splits.py     select N ACCEPT/class -> StratifiedGroupKFold 80/20 -> copy -> validate
```

All parameters are in `configs/data.yaml`; the class order is fixed in
`data/splits/class_mapping.json` (0 apple, 1 banana, 2 orange, 3 tomato, 4 cucumber).

## Reproduce

```bash
source .venv/bin/activate
python scripts/prepare_data.py                                    # metadata, candidates, pilot
python scripts/download_images.py --list data/splits/candidates.csv
python scripts/quality_control.py rotation-check                  # orientation figures
python scripts/quality_control.py process --list data/splits/candidates.csv
python scripts/quality_control.py distributions
python scripts/quality_control.py sheets --list ... --prefix ... --class-name ...
python scripts/quality_control.py record --sheet <id> --default ACCEPT --set "3=REJECT:sliced:note"
python scripts/quality_control.py pilot-report
python scripts/quality_control.py queue
python scripts/deduplicate.py hash
python scripts/deduplicate.py record --set P0001=different ...
python scripts/deduplicate.py groups
python scripts/quality_control.py merge
python scripts/create_splits.py --per-class N                     # NOT run yet
```

Visual decisions are data: they are stored in `data/splits/review/visual_review_claude_ai.csv`
(and `visual_review_human.csv` once the author reviews), so `merge` reproduces
`quality_review.csv` exactly.

## Key decisions

| Decision | Choice | Evidence |
|---|---|---|
| Image files | CVDF mirror, longest side <= 1024 px | Official CVDF README |
| Orientation | `raw` pixels; `Rotation` and EXIF ignored | 34-image experiment, `results/figures/pilot/rotation_check/`; no EXIF in any file |
| One crop per photo | Largest eligible box (ties: XMin, YMin) | Independence of examples |
| Min crop size | Shorter side >= 128 px (on the actual CVDF file) | 391 / 4,721 failed |
| Brightness / blur | **Measured, not used for rejection** | `results/figures/qc/technical_distributions.png`; brightness 1st pct 45.6, blur (Laplacian var, short side 224) 1st pct 6.6. Difficult images are kept on purpose. |
| Crop storage | JPEG quality 95 in `data/processed/crops/<class>/` | Raw photos untouched |
| Near-duplicates | pHash (64 bit) on crop and photo, Hamming <= 10, every pair visually checked | 72 pairs: 6 duplicate, 6 related, 60 different |
| Grouping | union-find over exact + all non-"different" pairs | 10 multi-image groups (21 images) |

## Current state (numbers from `data/splits/quality_review.csv`)

| | apple | banana | orange | tomato | cucumber | total |
|---|---|---|---|---|---|---|
| Candidates | 1022 | 730 | 964 | 1436 | 569 | 4721 |
| Downloaded | 1022 | 730 | 964 | 1436 | 569 | 4721 |
| Technical PASS | 958 | 692 | 863 | 1282 | 535 | 4330 |
| Technical FAIL (`too_small_px`) | 64 | 38 | 101 | 154 | 34 | 391 |
| Visually viewed (AI) | 44 | 48 | 42 | 45 | **535 (all)** | 714 |
| ACCEPT | 34 | 38 | 17 | 24 | **137** | 250 |
| REVIEW (needs human) | 1 | 3 | 8 | 4 | 55 | 71 |
| UNREVIEWED | 914 | 644 | 821 | 1237 | 0 | 3616 |

Cucumber is fully reviewed: **137 ACCEPT; at most 192 even if all 55 REVIEW cases are
accepted.** Main cucumber rejections: sliced 190, pickled/processed 52, salad 45,
prepared dish 26. Many REVIEW cases are "cucumber or zucchini?".

According to the frozen plan (minimum 300 per class) the split is **not** created, and no
other source is added automatically.

## Paused — next steps (when work resumes)

1. **Human review (author):** resolve the 55 cucumber `REVIEW` cases
   (`results/figures/contact_sheets/human_check_cucumber_REVIEW/`) and the 20 pilot `REVIEW`
   cases (`.../human_check_pilot_REVIEW/`). Record them with
   `python scripts/quality_control.py record --reviewer human --sheet <id> --default ... --set ...`.
2. **Decide the cucumber strategy:**

   | Option | Description | Notes |
   |---|---|---|
   | A (recommended) | Open Images only, smaller balanced N (~130–190/class, depends on step 1) | Single source; small validation set (~30/class) is a stated limitation |
   | B | Add Mukhiddinov 2022 (fresh) **equally to every class** | Two domains; white-background and provenance issues; same QC needed |
   | C | Audit Open Images **image-level** labels (no boxes) for more photos | Same source; counts unverified; needs a Phase-3A-style audit |
   | ✗ | Backup source for cucumber only | Not allowed: source would correlate with class |

3. Review the other classes from `data/splits/review/review_queue.csv` (random order) until
   N × `review_buffer` are accepted per class.
4. `python scripts/quality_control.py merge` → `python scripts/create_splits.py --per-class N`
   (writes `splits.csv`, `dataset_manifest.csv`, runs the Step-11 validation).
5. Create `data/splits/excluded.csv` (technical failures, visual rejects, duplicates) and initialise
   git (no push) before training.

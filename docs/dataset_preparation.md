# Dataset Preparation (Phases 3B–4)

Status on 2026-12-20: **Phase 4 complete.** Train/validation split created with strategy D and
validated (all checks in `results/tables/dataset_validation.csv` pass).
The previous version of this file (state before Phase 4) is archived in
`docs/archive/dataset_preparation_v1.md`.

## Pipeline

```
prepare_data.py      metadata -> candidates.csv (4,721 photos) -> pilot sample (frozen)
download_images.py   CVDF download (parallel, retries, resume, MD5 = ETag, Pillow verify)
quality_control.py   orientation check -> crop + technical QC -> queue -> merge
review_history.py    append-only review log: sheets, record, second-review import, status
sheets.py            Pillow contact sheets (large tiles + Flickr title; detail pages)
deduplicate.py       SHA-256 + pHash -> candidate pairs -> visual decision -> groups
create_splits.py     strategy D selection -> StratifiedGroupKFold 80/20 -> copy -> validate
dataset_report.py    distribution, class weights, figures, review galleries
```

All parameters are in `configs/data.yaml`; the class order is fixed in
`data/splits/class_mapping.json` (0 apple, 1 banana, 2 orange, 3 tomato, 4 cucumber).

## Reproduce Phase 4

```bash
source .venv/bin/activate
cd scripts
python review_history.py init                                   # import R1 decisions (once)
python review_history.py second-review --input ../data/splits/review/second_review_chatgpt_input.csv
python review_history.py sheets --source recheck                # R3 detail pages
python review_history.py sheets --source accept --class-name cucumber   # R4 sheets
python review_history.py sheets --source pool --class-name orange --first 1 --last 28 \
       --per-sheet 30 --cols 6 --tile 225                       # R5 sheets (queue order)
python review_history.py record --sheet pool_v2_orange_001 --round R5_ai_pool_v2 \
       --default ACCEPT --set "3=REJECT:sliced" --set "9=REJECT:wrong_label:mandarin:title"
python review_history.py status
python quality_control.py merge                                 # -> data/splits/quality_review.csv
python create_splits.py                                         # cap 300 (configs/data.yaml)
python dataset_report.py                                        # tables, figures, galleries
python create_splits.py --validate-only
```

Visual decisions are data (`data/splits/review_history.csv`), so `merge`, `create_splits.py`
and `dataset_report.py` reproduce every table exactly.

## Key decisions

| Decision | Choice | Evidence |
|---|---|---|
| Image files | CVDF mirror, longest side <= 1024 px | Official CVDF README |
| Orientation | `raw` pixels; `Rotation` and EXIF ignored | 34-image experiment, `results/figures/pilot/rotation_check/` |
| One crop per photo | Largest eligible box | Independence of examples |
| Min crop size | Shorter side >= 128 px | 391 / 4,721 failed |
| Brightness / blur | Measured, **not** used for rejection | `results/figures/qc/technical_distributions.png` |
| Visual QC | Rubric 2.0, `docs/qc_rubric.md` | Label noise, `docs/label_noise_analysis.md` |
| Near-duplicates | pHash <= 10 on all PASS crops/photos (72 pairs, all visually checked) **plus Phase 4 re-check on the ACCEPT set** (crop <= 12, photo <= 14): 72 pairs, 61 new cross-author pairs viewed, all "different" | `data/splits/duplicates.csv`, `data/splits/dedup_revalidation.csv` |
| Duplicate representative | One image per confirmed-duplicate cluster (smallest ACCEPT id); 2 removed | `data/splits/excluded.csv` |
| Split groups | near-duplicate groups ∪ same Flickr author (917 split groups) | Photos of one photographer/session never cross the split |
| Selection | **Strategy D**: min(300, eligible) per class, whole near-duplicate groups, seed 42 | `configs/data.yaml: cap_per_class` |
| Split | StratifiedGroupKFold k=5, one fold = validation (≈20 %), seed 42 | `data/splits/splits.csv` |

## Final numbers (`results/tables/phase4_summary.csv`)

| Class | Candidates | Technical PASS | AI reviewed | ACCEPT | REJECT | REVIEW | UNREVIEWED | Duplicates removed | Selected | Train | Val | Class weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apple | 1022 | 958 | 494 | 320 | 174 | 0 | 464 | 1 | 300 | 240 | 60 | 0.853 |
| banana | 730 | 692 | 468 | 315 | 153 | 0 | 224 | 1 | 300 | 240 | 60 | 0.853 |
| orange | 964 | 863 | 863 | 276 | 587 | 0 | 0 | 0 | 276 | 221 | 55 | 0.926 |
| tomato | 1436 | 1282 | 615 | 324 | 291 | 0 | 667 | 0 | 300 | 240 | 60 | 0.853 |
| cucumber | 569 | 535 | 535 | 103 | 432 | 0 | 0 | 0 | 103 | 82 | 21 | 2.495 |
| **total** | 4721 | 4330 | 2975 | 1338 | 1637 | 0 | 1355 | 2 | **1279** | **1023** | **256** | |

REJECT/REVIEW/UNREVIEWED here count technical-PASS images only; the 391 technical failures are
listed separately (`results/tables/technical_rejections.csv`). 57 eligible images
(apple 19, banana 14, tomato 24) were not drawn because of the cap (`over_class_cap`).

Every one of the 4,721 candidates is either in `splits.csv` or in `excluded.csv` with a reason
(stage: download / technical_qc / visual_review / deduplication / selection).

## Output files

| File | Content |
|---|---|
| `data/splits/class_mapping.json` | fixed class ↔ id mapping |
| `data/splits/splits.csv` | image_id, class, split, group_id, split_group, file_path |
| `data/splits/dataset_manifest.csv` | provenance (author, licence, URLs, hashes), box, review round |
| `data/splits/excluded.csv` | every unused candidate with stage, reason, confused_with |
| `data/splits/quality_review.csv` | technical + current visual decision for all 4,721 candidates |
| `data/splits/review_history.csv` | append-only log of all review events (R1–R5) |
| `data/splits/dedup_revalidation.csv` | Phase 4 extended near-duplicate check |
| `data/processed/{train,val}/<class>/` | copies of the selected crops (git-ignored) |
| `results/tables/*.csv`, `results/figures/phase4/*.png` | report tables and charts |
| `results/figures/final_review/<class>/` | contact sheets of all selected images (local only) |
| `results/figures/label_noise_examples/` | wrong-label and accepted-vs-rejected galleries (local only) |

## Limitations

* All visual decisions are **AI-assisted** (Claude; one second-opinion round by ChatGPT).
  No human review has been recorded yet.
* Contact-sheet review of small crops can miss details; titles were used as supporting
  evidence, which may introduce errors in both directions.
* Cucumber has only 103 images (82 train / 21 val); orange 276. The validation estimate for
  cucumber is therefore noisy (one error = 4.8 percentage points).
* The cut-off of R5 (stopping rule) leaves 1,355 PASS images UNREVIEWED; they are not used.
* A few accepted images show hands or partial faces in the background; they are kept in the
  dataset but the review galleries are not published.

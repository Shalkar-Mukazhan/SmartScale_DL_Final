# Pilot Quality Assessment Report (Phase 3B)

Date: 2026-12-19

## Design (frozen before viewing)

- Pool: 4,721 Open Images candidate photos (apple 1022, banana 730, orange 964,
  tomato 1436, cucumber 569). Filters: valid box, `IsDepiction != 1`, `IsInside != 1`,
  one target class per photo, box width and height >= 10 % of the image.
- One crop per photo: the largest eligible box (ties: smaller `XMin`, then `YMin`).
- Sample: 50 photos per class, candidates sorted by `ImageID`, `random_state=42`,
  without replacement (`scripts/prepare_data.py --step pilot`).
- Freeze record: `data/splits/pilot/pilot_sample.sha256`
  (`0900cb171d09785a5cbcb765f6aecbf1b1338361d59ded1de82e102b0bdb9c1d`), written before
  download. There is no git repository yet, so no commit could be made.
- Rubric: `docs/qc_rubric.md` v1.0, written before the review.
- Denominator: always 50 per class; failed / too-small images are counted as REJECT,
  never replaced.

## Orientation experiment

34 photos (19 with `Rotation` ≠ 0, 15 with `Rotation` missing) were drawn with the box on
(a) the raw stored pixels and (b) the image rotated by `Rotation`
(`results/figures/pilot/rotation_check/`, 9 figures, all viewed).

- None of the 280 downloaded CVDF files has an EXIF Orientation tag.
- On raw pixels the box lies on the product in every case. After applying `Rotation`, the box
  misses the product in many cases (e.g. `0018c5388922350a`, `7639be794e7c4264`,
  `418cdb0197426a92`, `61931ff217c5cc6`).
- `Rotation` is not consistent with CVDF pixels: it turns some sideways photos upright
  (`268b54fe8edc8bd8`) but turns some upright photos sideways (`61931ff217c5cc6`).

**Rule: `raw`.** Crop the stored pixels with the normalized box; apply neither `Rotation`
nor EXIF. This is one rule, so double rotation cannot happen. Some crops stay sideways,
which is acceptable for produce (items lie in any orientation on a checkout scale).

## Technical result

22 / 250 crops (8.8 %) failed `too_small_px` (shorter side < 128 px). All 250 downloads
succeeded (MD5 = S3 ETag).

## Visual review

All 228 technically valid pilot crops were **viewed** by the AI reviewer (Claude, multimodal)
on 21 contact sheets (photo + red box + crop, 12 pairs per sheet), recorded with
`reviewer = claude_ai`, `review_method = ai_contact_sheet`. **No human review yet.**
The 20 `REVIEW` cases are on `results/figures/contact_sheets/human_check_pilot_REVIEW/`
for the author.

## Results (`results/tables/pilot_summary.csv`)

| Class | ACCEPT | REJECT | REVIEW | Acceptance | 95 % Wilson | If REVIEW → ACCEPT | Pool | Est. usable (95 % range) |
|---|---|---|---|---|---|---|---|---|
| apple | 34 | 15 | 1 | 0.68 | 0.54–0.79 | 0.70 | 1022 | 695 (553–809) |
| banana | 38 | 9 | 3 | 0.76 | 0.63–0.86 | 0.82 | 730 | 555 (456–625) |
| orange | 17 | 25 | 8 | 0.34 | 0.22–0.48 | 0.50 | 964 | 328 (216–461) |
| tomato | 24 | 22 | 4 | 0.48 | 0.35–0.62 | 0.56 | 1436 | 689 (499–882) |
| cucumber | 14 | 32 | 4 | 0.28 | 0.18–0.42 | 0.36 | 569 | 159 (99–237) |

Rejection reasons (`results/tables/pilot_rejection_reasons.csv`):

| Class | sliced | salad | prepared_dish | processed_product | cooked | wrong_label | depiction | too_small_px |
|---|---|---|---|---|---|---|---|---|
| apple | 2 | 0 | 1 | 2 | 0 | 4 | 0 | 6 |
| banana | 3 | 0 | 1 | 0 | 2 | 0 | 1 | 2 |
| orange | 13 | 0 | 1 | 0 | 0 | 1 | 2 | 8 |
| tomato | 4 | 7 | 6 | 0 | 0 | 0 | 0 | 5 |
| cucumber | 18 | 4 | 2 | 6 | 1 | 0 | 0 | 1 |

Interpretation: in Open Images, *Cucumber*, *Tomato* and *Orange* are mostly food in
culinary contexts (slices, salads, pickles). Apples were often confused with peaches.

## Decision against the pre-registered rule

Rule: N = largest of {500, 400, 300, 200} with `pool × wilson_low ≥ N` for every class.

- cucumber: 569 × 0.175 ≈ 99, which is below 200. Even the point estimate (159) and the optimistic
  bound (REVIEW accepted, 0.36 → ~205) do not reach 300.
- orange: 964 × 0.224 ≈ 216, so 300 is not guaranteed.

**Open Images alone cannot be expected to give 300 usable cucumbers.** The pilot does not
guarantee any final size. The real count is established by reviewing the full cucumber pool
(see `docs/dataset_preparation.md`).

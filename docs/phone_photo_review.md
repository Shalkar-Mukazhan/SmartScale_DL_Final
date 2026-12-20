# Smartphone test photos: audit and author review (Phase 10)

Originals: `test/` (264 HEIC from iPhone 16 Pro, git-ignored with the anchored rule `/test/`).
They are only read: never renamed, moved, re-saved or re-tagged. `verify` compares SHA-256.

```
python scripts/audit_phone_photos.py inventory   # hashes, EXIF facts, metrics, 1024-px private thumbnails
python scripts/audit_phone_photos.py sheets      # numbered contact sheets (12 per page, capture order)
python scripts/audit_phone_photos.py verify      # originals unchanged?
python scripts/review_phone_photos.py compile    # visual notes -> CSV tables + review.html
python scripts/review_phone_photos.py summary    # audit tables -> dataset_summary.csv
python scripts/review_phone_photos.py import ~/Downloads/human_confirmation_v2.csv
python scripts/review_phone_photos.py export     # only after confirmation: public copies without EXIF/GPS
```

Review pages: `review.html` (first version, kept) and `review_v2.html` (current; 8 photos per page,
confirmation per inspected group). The v2 export writes `[composition=one|group]` at the start of
`human_notes`; `import` turns it into `human_composition` and blank lighting/packaging of a
confirmed row into `unknown`. Design revision: see docs/analysis_plan.md (2026-12-20).

Everything is written to `data/private/audit/` (git-ignored). Image id = `P` + camera file number
(IMG_5740.HEIC -> P5740), stable when photos are added. Capture order = EXIF DateTimeOriginal + subseconds.

## Provisional vs confirmed
`ai_*` columns come from Claude's visual inspection of every contact sheet (ambiguous photos also
enlarged). They are suggestions only. `human_*` columns are written only by `import`, from the CSV the
author exports from `review.html`; a photo counts as confirmed only when the author ticked it.

## Physical objects and series (revised 2026-12-20)
`object_id` = one physical product (used by the object-level bootstrap). The optional manifest column
`series_id` = `<object_id>_sNN` = one photographic setup of that object. `object_id` may be `unknown`.
A named series must contain A-D; photos without a series are unmatched. Matched A-D is not required
for inclusion. Required manifest columns now include `composition` and `human_confirmed`.

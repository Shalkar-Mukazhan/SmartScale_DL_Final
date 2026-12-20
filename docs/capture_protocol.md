# Smartphone Test-Set Capture Protocol

The smartphone test set is the **out-of-domain** test: our own iPhone photographs of real
products, never used for training, validation, threshold or temperature selection. It is
frozen and published on GitHub **before** the first training run (`docs/evaluation_protocol.md`).

## Design: 2 × 2 conditions per physical object

Every physical object (one specific apple, one specific banana, …) is photographed
four times, in a fixed order:

| Order | Condition | lighting | packaging | Template column |
|---|---|---|---|---|
| 1 | A | normal | none | `normal_no_bag` |
| 2 | B | normal | transparent | `normal_transparent_bag` |
| 3 | C | low | none | `low_no_bag` |
| 4 | D | low | transparent | `low_transparent_bag` |

Because the same object appears in all four conditions, A/B/C/D differ only in light and
packaging (matched design). The `object_id` (`apple_01` … `cucumber_12`) is used for the
cluster/object-level bootstrap, so a new physical object must get a new id and one object
must never be used for two products.

## Plans

| Plan | Objects per class | Objects | Photos | Notes |
|---|---|---|---|---|
| **Main (minimum)** | 10 | 50 | **200** | exactly the required minimum; one bad photo means a re-shoot |
| **Recommended** | 12 | 60 | **240** | margin for re-shoots, narrower confidence intervals |
| Alternative (fewer objects of one product) | e.g. cucumber 8, others 11 | 52 | 208 | allowed: every class present, ≥ 200 photos; report the imbalance and use macro-F1 |

`--plan` tells the scripts the order you shot in, e.g.
`--plan apple:12,banana:12,orange:12,tomato:12,cucumber:12` or
`--plan apple:11,banana:11,orange:11,tomato:11,cucumber:8`.
Fewer than 200 photos or a missing class is refused by the validator.

## Shooting instructions (iPhone)

* Camera app, normal photo mode (1×), **no** Live Photo, **no** Portrait mode, no filters,
  flash off. HEIC or JPEG are both fine (`pillow_heif` reads HEIC).
* One product per photo, whole product visible, roughly filling a third to half of the frame.
* **Normal light:** daylight or room light. **Low light:** a dim room / one lamp far away,
  the product still recognisable to a human (not black).
* **Transparent packaging:** an ordinary thin transparent produce bag, closed loosely.
* Vary backgrounds (table, counter, cloth, plate) and angles (top, side, 45°) **between
  objects**, keep them the same within one object's four photos; write them in the template.
* No faces, hands with rings/tattoos, documents, screens, receipts, addresses or windows
  showing the street in the frame. Check every photo on the contact sheets.
* Shoot strictly object by object in the order A, B, C, D, class by class in plan order.
  Then the draft template can pre-fill file names in shooting order. Delete failed
  shots **on the phone** before importing, or fill the file names by hand.
* Mixed-product stress test (optional, separate): photos with 2–3 products together, into
  `data/private/mixed/`. They never go into the main test set.

## Import and labelling

```bash
source .venv/bin/activate
# 1. copy ALL originals unchanged (AirDrop / Image Capture) into data/private/home/
python scripts/prepare_phone_test.py scan --plan apple:10,banana:10,orange:10,tomato:10,cucumber:10
#    -> data/private/phone_work/inventory.csv      photo number, capture time, SHA-256,
#                                                  exact duplicates, possible near-duplicates
#    -> data/private/phone_work/contact_sheets/   numbered sheets for checking
#    -> data/private/phone_work/labeling_template.csv   one row per object
# 2. open the contact sheets and the template; for EVERY row check/fill
#    true_label, the 4 file names, background, angle, then human_confirmed = yes
# 3. anonymised export + validation
python scripts/prepare_phone_test.py export
python scripts/validate_phone_test.py           # must print PASSED
# 4. look at data/private/phone_work/privacy_check/*.png (final public images)
# 5. freeze and publish (docs/evaluation_protocol.md section 1)
python scripts/freeze_test_set.py
```

The template is never overwritten once a row is confirmed. If the photo count does
not equal 4 × planned objects, file names are **not** pre-filled (a missing photo would
shift every later row); fill them from the contact sheets.

## What the export does

* reads originals only (never modified, renamed or deleted; `data/private/` is git-ignored);
* applies EXIF orientation, converts Display P3 → sRGB, RGB, longest side ≤ 1600 px;
* writes a **new** JPEG (quality 92) without EXIF, GPS, XMP, ICC or maker notes and checks
  that none remain;
* names files `<object_id>_<lighting>_<packaging>.jpg`, e.g. `apple_01_normal_none.jpg`,
  in `data/test_public/images/<class>/`;
* writes `test_manifest.csv` with the SHA-256 of the **final** file and the `condition` column;
* the link public name → original file is kept only in
  `data/private/phone_work/public_mapping.csv` (private);
* refuses if any row is unconfirmed, if an export already exists (unless
  `--replace-unfrozen`, which archives it to `phone_work/old_exports/`), and always once
  `FREEZE.json` exists.

Stress test: `mixed-scan` → fill `mixed_template.csv` (`true_labels` separated by `;`) →
`mixed-export` → `data/stress_test/` with `stress_manifest.csv`.

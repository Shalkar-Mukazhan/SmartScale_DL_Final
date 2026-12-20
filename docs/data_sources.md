# Data Sources

## Training / validation data: Google Open Images V7 (bounding-box subset)

| Item | Value |
|---|---|
| Dataset | Open Images Dataset V7 (boxable subset; boxes from V5/V6 release files) |
| Publisher | Google LLC |
| Image license | Images are listed as **CC BY 2.0** (verified for all 4,721 candidate photos via the `License` column). Google gives no warranty about the license of each image, so the per-image author and URL are kept for attribution. |
| Annotation license | CC BY 4.0 (Google LLC) |
| Image files used | CVDF public mirror `https://open-images-dataset.s3.amazonaws.com/{split}/{ImageID}.jpg`, rescaled by CVDF to at most 1024 px on the longest side. No account or API key needed. |
| Documentation | https://storage.googleapis.com/openimages/web/download_v7.html, https://storage.googleapis.com/openimages/web/factsfigures_v7.html, https://github.com/cvdfoundation/open-images-dataset |

### Official files used

| Purpose | URL |
|---|---|
| Class names | https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv |
| Boxes (train) | https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv |
| Boxes (validation) | https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv |
| Boxes (test) | https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv |
| Image metadata (license, author, Rotation) | https://storage.googleapis.com/openimages/2018_04/{train,validation,test}/…-images-…-with-rotation.csv |

All three official Open Images splits are used as one **source pool**. We do not reproduce the
Open Images benchmark; our evaluation uses our own smartphone test set.

### Class mapping (fixed, `data/splits/class_mapping.json`)

| class_id | class_name | Open Images name | MID |
|---|---|---|---|
| 0 | apple | Apple | /m/014j1m |
| 1 | banana | Banana | /m/09qck |
| 2 | orange | Orange (fruit) | /m/0cyhj_ |
| 3 | tomato | Tomato | /m/07j87 |
| 4 | cucumber | Cucumber | /m/015x4r |

### Attribution

Every selected image has `author`, `author_profile_url`, `title`, `landing_url`, `license`
in `data/splits/dataset_manifest.csv`. Images themselves are **not** redistributed in this
repository (`data/raw/` and `data/processed/` are git-ignored); they are rebuilt with the scripts.

### Citation

Kuznetsova, A., Rom, H., Alldrin, N., Uijlings, J., Krasin, I., Pont-Tuset, J., Kamali, S.,
Popov, S., Malloci, M., Kolesnikov, A., Duerig, T., Ferrari, V. (2020).
*The Open Images Dataset V4: Unified image classification, object detection, and visual
relationship detection at scale.* International Journal of Computer Vision, 128, 1956–1981.

### Use in Phase 4

Only Open Images is used (single source for all classes). Of 4,721 candidate photos,
1,279 crops were selected after technical QC, visual QC (rubric 2.0, AI-assisted) and
deduplication: apple 300, banana 300, orange 276, tomato 300, cucumber 103 (strategy D,
`docs/dataset_preparation.md`). The labels contain substantial noise
(`docs/label_noise_analysis.md`).

## Backup source (not used)

Mukhiddinov, M., Muminov, A., Cho, J. (2022). *Improved Classification Approach for Fruits and
Vegetables Freshness Based on Deep Learning.* Sensors 22(21): 8192.
Kaggle: `muhriddinmuxiddinov/fruits-and-vegetables-dataset` (CC0, citation requested).
Fresh folders verified in Phase 3A: apple 612, banana 624, orange 609, tomato 604, cucumber 608.
Not used in Phase 4: adding a second source (or adding it only for cucumber) would correlate
source with class or mix two domains; strategy D keeps one source and handles imbalance with
class weights (`docs/class_imbalance.md`).

## Rejected sources (Phase 3A)

| Source | Reason |
|---|---|
| Kaggle `swoyam2609/fresh-and-stale-classification` | Contains augmented copies (`rotated_by_`, `saltandpepper_`, `translation_`, `vertical_flip_` prefixes, 4,592 files) and 1,441 identical file names across Train/Test |
| Roboflow FreshAltert2.0 | Export already augmented; provenance of source images not documented; page not machine-readable (HTTP 403) |
| Grocery Store Dataset (Klasson et al.) | Smartphone photos in stores: too close to our test domain, would remove the web→smartphone shift we study |
| Fruits-360 | Video frames, artificial white background |

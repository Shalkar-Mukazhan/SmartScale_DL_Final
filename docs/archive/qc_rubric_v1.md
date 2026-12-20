# Quality Control Rubric (frozen before the pilot review)

Version: 1.0 — written 2026-12-19, **before** any pilot image was viewed.
If this rubric changes during review, every already reviewed image is reviewed again
and the change is logged at the bottom of this file.

## Principle

Images are rejected for **invalid label or irrelevant domain**, never because they look
*difficult* for a neural network. Occlusion, packaging, unusual varieties, clutter and
poor lighting are kept: they are realistic for a self-checkout camera, and removing
them would make the validation set artificially easy (inflating validation accuracy,
the measured domain drop, and biasing temperature / threshold fitting).

## Unit of review

One crop per original photograph (the largest eligible bounding box).
The decision concerns the **crop**; the full photo with the box drawn is shown in the pilot
to judge context and box correctness.

## Statuses

| Status | Meaning |
|---|---|
| `ACCEPT` | Meets all ACCEPT criteria |
| `REJECT` | Meets at least one REJECT criterion (one primary reason code) |
| `REVIEW` | Reviewer cannot decide; needs a second (human) look |
| `UNREVIEWED` | Not visually inspected yet. **Never treated as ACCEPT.** |

Decision rule for `REVIEW` (fixed in advance): if the product class is unambiguously
identifiable and the product is raw and uncut, the human reviewer resolves `REVIEW -> ACCEPT`.

## ACCEPT criteria (all must hold)

1. Correct product class.
2. Raw, unprocessed, **uncut** product.
3. Product identity recognizable from the crop.
4. Sufficient visibility: whole or substantially whole (roughly half or more of the product
   visible, not cut).
5. Allowed: several products of the same class; transparent packaging / net bags;
   natural colour and shape variation (green tomato, mini cucumber, red/green/yellow apple);
   cluttered backgrounds; partial occlusion if still recognizable; market stalls and shelves.

## REJECT reason codes (one primary code per image)

| Code | Meaning |
|---|---|
| `wrong_label` | Product is not the labelled class |
| `sliced` | Cut, sliced, peeled, halved product |
| `cooked` | Cooked, baked, fried, grilled product |
| `prepared_dish` | Product is part of a dish / meal / sandwich / pizza |
| `salad` | Salad or mixed chopped food |
| `depiction` | Drawing, illustration, toy, plastic/artificial fruit, logo, print |
| `severe_blur` | Blur so strong that identity cannot be determined |
| `invalid_crop` | Box does not contain the product (misaligned, wrong orientation) |
| `barely_visible` | Product occupies only a tiny / heavily hidden part of the crop |
| `ambiguous_identity` | Class cannot be determined from the crop (e.g. tomato vs red apple) |
| `mixed_content` | Another product type covers roughly 1/3 or more of the crop |
| `text_overlay` | Large text / watermark obscuring the product |
| `processed_product` | Juice, jam, dried, canned, pickled, or product-shaped packaging |
| `too_small_px` | Shorter crop side < 128 px (automatic, technical) |
| `unavailable` | Download failed or file unreadable (automatic, technical) |

## Reviewer roles

| `reviewer` | `review_method` | Description |
|---|---|---|
| `claude_ai` | `ai_contact_sheet` | AI-assisted visual review of crops on contact sheets (Claude, multimodal model). Only images that actually appeared on a viewed sheet are marked. |
| `human` | `human_contact_sheet` | Review by the project author (final authority, resolves `REVIEW`). |

AI-assisted decisions are recorded separately from human decisions and are never presented
as human review.

## Change log

- 1.0 (2026-12-19): initial version.

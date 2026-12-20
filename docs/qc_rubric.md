# Quality Control Rubric

Current version: **2.0** (Phase 4, 2026-12-19/20).
Version 1.0 (frozen before the pilot, 2026-12-19) is kept unchanged in
`docs/archive/qc_rubric_v1.md`.

## Why the rubric was revised (honest history)

Rubric 1.0 was written **before** any image was viewed. During Phase 3B the pilot and the full
cucumber review showed that the Open Images labels contain much more **label noise** than
expected: many "cucumber" boxes show zucchini / summer squash / pickles, many "orange" boxes show
mandarins, lemons or grapefruit, some "apple" boxes show peaches, nectarines or plums.
An AI-assisted **second opinion** (ChatGPT, on 7 contact sheets, provided by the author) flagged
49 images to exclude and 22 to re-check, several of which rubric 1.0 had accepted.

Rubric 2.0 is therefore a **post-hoc revision** motivated by observed label noise. It is not
presented as a rule that existed before the pilot. Consequences of this choice:

* every image accepted under 1.0 (250 images) was reviewed again under 2.0 (round R4);
* all remaining decisions were made under 2.0 only (round R5);
* every decision of every round is kept in the append-only log
  `data/splits/review_history.csv` (latest event = current decision).

## Principle (unchanged)

Reject for **wrong label, unclear identity or irrelevant domain**, never because an image looks
*difficult*. Occlusion, packaging, unusual varieties, clutter, low light, unusual angles, groups
of items, colour variation (green tomatoes, green oranges, red/yellow/green apples, red bananas)
are kept: they are realistic for a self-checkout camera.

**New in 2.0 — quality over quantity:** if the identity of the product cannot be confirmed
visually (e.g. mandarin vs orange, zucchini vs cucumber, plum vs dark apple), the image is
excluded (`unresolved_identity`), even if the label might be correct.

## Statuses

| Status | Meaning |
|---|---|
| `ACCEPT` | Meets all ACCEPT criteria |
| `REJECT` | At least one REJECT criterion (one primary reason code) |
| `REVIEW` | Needs another look (v2: resolved individually; if still uncertain -> REJECT) |
| `UNREVIEWED` | Never inspected. **Never treated as ACCEPT, never used in splits.** |

## ACCEPT criteria (all must hold)

1. Correct class, confirmed **visually** (the Flickr title is only supporting evidence).
2. Raw, whole, uncut, unpeeled product (natural blemishes, rot spots and stickers allowed).
3. Identity recognisable from the crop.
4. Product substantially visible (about half or more).
5. Real photograph (not a drawing, toy, sculpture, heavy graphic filter or grayscale photo).
6. The crop is dominated by the labelled class (other produce only as minor background).

## Class-specific criteria (new in 2.0)

| Class | Exclude (reason code -> `confused_with`) | Keep |
|---|---|---|
| apple | peach, nectarine, plum/pluot, apricot, pear, quince, pomegranate, cherry (`wrong_label` or `unresolved_identity`); caramel / candy / toffee apples (`processed_product`); bitten, cored, peeled, carved (`sliced`); letters/hearts printed on the skin (`text_overlay` / `depiction`) | all colours and varieties, crab apples, rotten / bruised whole apples, apples on trees |
| banana | peeled or partly peeled, peel only, slices (`sliced`); writing or drawings on the peel (`text_overlay` / `depiction`); toys, drawings, artworks (`depiction`); cooked / fried / boiled (`cooked`); mixed fruit bowls and stalls (`mixed_content`) | green, ripe, overripe, black, red bananas, plantains, bunches on the plant, stickers |
| orange | mandarin / clementine / tangerine / satsuma / mikan (when clearly identifiable or titled so), lemon, lime, grapefruit, pomelo, kumquat, bergamot, tangelo (`wrong_label`); ambiguous small or yellow citrus (`unresolved_identity`); slices, peeled, peel close-ups (`sliced`) | green or blemished oranges (not rejected only for green colour), navel and blood oranges when whole, net bags |
| tomato | cherries, red peppers (also stuffed / peppadew), persimmons, rose hips, tomatillos, eggplants, other *Solanum* fruits (`wrong_label` / `unresolved_identity`); sliced, cooked, roasted, sun-dried, salads, caprese, pizza, bruschetta (`sliced` / `cooked` / `processed_product` / `salad` / `prepared_dish`) | red, yellow, orange, green, striped and heirloom tomatoes, cherry and plum tomatoes, on the vine, in packs |
| cucumber | zucchini / courgette, summer squash, gourds, marrows, melons, papaya, avocado (`wrong_label`); unclear cucurbits (`unresolved_identity`); pickled (`processed_product`); sliced, salads (`sliced` / `salad`) | smooth, ridged, spiny, pale, mini and long cucumbers, market piles |

## REJECT reason codes

| Code | Meaning |
|---|---|
| `wrong_label` | Clearly another object (fill `confused_with`) |
| `unresolved_identity` | **v2.** Identity cannot be confirmed visually (fill `confused_with` with the likely alternative) |
| `ambiguous_identity` | v1 code with the same meaning (kept for old records) |
| `sliced` | Cut, sliced, peeled, halved, bitten, cored, carved |
| `cooked` | Cooked, baked, fried, grilled, boiled, blanched |
| `prepared_dish` | Part of a dish / meal / sandwich / pizza |
| `salad` | Salad or mixed chopped food |
| `processed_product` | Pickled, dried, candied, caramel-coated, juice |
| `depiction` | Drawing, painting, toy, sculpture, logo, collage, heavy filter, grayscale photo, drawn face |
| `text_overlay` | Writing on the product / large text overlay |
| `mixed_content` | Other produce takes a large part of the crop; also an identifiable face dominating the crop |
| `severe_blur` | Blur so strong that identity cannot be confirmed |
| `texture_closeup` | **v2.** Extreme close-up of a surface, no recognisable product shape |
| `barely_visible` | Product tiny or mostly hidden (leaves, bag, darkness) |
| `invalid_crop` | Box misaligned **or extreme aspect ratio (about 1:3 or more)** that would be heavily distorted when resized |
| `too_small_px` | Shorter crop side < 128 px (automatic) |
| `unavailable` | Download failed / unreadable (automatic) |

## Review rounds and reviewer roles

| Round | Who | Method | What |
|---|---|---|---|
| R1_ai_v1 | `claude_ai` | `ai_contact_sheet` | Pilot + full cucumber review under rubric 1.0 (714 images) |
| R2_chatgpt_second_review | `chatgpt_ai_via_author` | `ai_second_opinion_contact_sheet` | Second AI opinion on 7 sheets: 75 positions = 71 unique images, 49 EXCLUDE -> REJECT, 22 RECHECK -> REVIEW. Reason codes were assigned by Claude when transcribing. **This is an AI review, not a human review.** |
| R3_ai_detail_recheck | `claude_ai` | `ai_individual_inspection` | The 22 RECHECK images, one detail page each (full photo + box + enlarged crop): 3 ACCEPT, 19 REJECT |
| R4_ai_accept_recheck_v2 | `claude_ai` | `ai_contact_sheet_large` / `ai_individual_inspection` | All 250 v1 ACCEPT images re-checked under 2.0: 199 kept, 51 changed to REJECT |
| R5_ai_pool_v2 | `claude_ai` | `ai_contact_sheet_large` | Unreviewed pool in the frozen seed-42 queue order, 30 crops per sheet (large tiles + Flickr title) |

**No human (author) review has been recorded yet.** If the author reviews images later, the
decisions go to `data/splits/review/visual_review_human.csv` and override AI decisions in
`quality_control.py merge`.

## Stopping rule for R5 (fixed before R5 started)

Sheets are reviewed **in queue order** (no cherry-picking) and a class is stopped after the
first complete sheet at which it has about 310–315 ACCEPT (buffer above the cap of 300 for
duplicate losses), or when its pool is exhausted. Images after that point stay `UNREVIEWED`
and are never used.

## Change log

- 1.0 (2026-12-19): initial version (archived).
- 2.0 (2026-12-19/20): class-specific criteria; `unresolved_identity` and `texture_closeup`;
  stricter treatment of title evidence (mandarin/tangerine titles, peach/plum titles);
  extreme aspect ratio as `invalid_crop`; grayscale photos as `depiction`; identifiable faces
  dominating a crop as `mixed_content`; REVIEW resolved individually, uncertain -> REJECT;
  all 250 v1 ACCEPT images re-reviewed.

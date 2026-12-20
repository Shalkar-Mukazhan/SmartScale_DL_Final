# Label Noise in the Open Images Candidates

Numbers from `data/splits/quality_review.csv`, `results/tables/label_noise_summary.csv` and
`results/tables/visual_rejection_reasons.csv` (final decision per image, rubric 2.0,
AI-assisted review). Figures: `results/figures/phase4/03_visual_rejection_reasons.png`,
`07_label_noise_confusions.png`; image galleries (local only):
`results/figures/label_noise_examples/`.

## How much label noise

Only images that were actually viewed are counted (2,975 technical-PASS images).

| class | viewed | wrong_label | unresolved_identity | label-related total | % of viewed |
|---|---|---|---|---|---|
| apple | 494 | 28 | 25 | 53 | 10.7 % |
| banana | 468 | 1 | 3 | 4 | 0.9 % |
| orange | 863 | 130 | 75 | 205 | 23.8 % |
| tomato | 615 | 21 | 24 | 45 | 7.3 % |
| cucumber | 535 | 70 | 11 | 81 | 15.1 % |

Most rejections are **not** label errors but domain mismatch: sliced (667), prepared dishes
(106), mixed content (94), depictions (91), salads (83), processed (76), cooked (39).
For the classifier both kinds matter: a crop of an orange slice is "orange" by label but not a
whole product at a self-checkout.

## What the mislabelled images really show

| class | main confusions (`confused_with`, wrong + unresolved) |
|---|---|
| orange | mandarin/clementine/tangerine 68, lemon 47, grapefruit 24, lime 15, kumquat 8, tangelo 5, unspecified 18 |
| cucumber | zucchini/courgette 51, summer squash 5, gourd 3, papaya 1, avocado 1, other/unspecified 20 |
| apple | peach 15, plum/pluot 12, nectarine 5, pear 3, pomegranate 2, cherry 2, apricot 2, unspecified 10 |
| tomato | red pepper 10, persimmon 4, plum 3, rose hip 2, eggplant 2, cherry 2, other/unspecified 17 |
| banana | 4 images only (e.g. a banana slug; unspecified objects) |

Likely explanation (not verified per image): Open Images was annotated at very large scale, and
visually similar categories (citrus, cucurbits, stone fruit, red Solanaceae)
are easily confused, and image-level tags such as "Orange" may refer to the colour or to
"citrus" in general.

## Effect on previously accepted images (rubric 1.0 -> 2.0)

All 250 images accepted under rubric 1.0 were reviewed again (round R4):

| class | v1 ACCEPT | still ACCEPT | changed to REJECT | main reasons |
|---|---|---|---|---|
| apple | 34 | 29 | 5 | nectarine 2, plum 1, unresolved 2 |
| banana | 38 | 38 | 0 | – |
| orange | 17 | 9 | 8 | wrong label 3 (mandarin 2, kumquat 1), unresolved 4, blur 1 |
| tomato | 24 | 23 | 1 | red pepper (unresolved) |
| cucumber | 137 | 100 | 37 | wrong label 15 (zucchini 13, squash 1, papaya 1), unresolved 7, pickled 8, other 7 |

Three cucumber images marked RECHECK by the second opinion were accepted after individual
inspection (R3), so cucumber ends with 103 ACCEPT.

## Second AI opinion (ChatGPT, round R2)

The author provided a ChatGPT review of 7 contact sheets: 75 positions (71 unique images; 4
images appeared on two sheets with consistent decisions), 49 EXCLUDE and 22 RECHECK. EXCLUDE was
applied as REJECT; every RECHECK image was inspected individually on a detail page (photo + box +
enlarged crop): 3 ACCEPT, 19 REJECT (zucchini 6, gourd 2, lemon 4, melon, plum, ugli fruit,
dish, berries, unresolved 3). This is recorded as an AI second opinion, **not** as human review.

## Consequences for the project

* Training on unfiltered Open Images labels would teach "orange" ≈ any citrus and
  "cucumber" ≈ any green cucurbit; the smartphone test set (real oranges, cucumbers) would then
  show errors that are caused by training labels, not by domain shift.
* The cleaning is itself a source of bias: borderline images (small mandarin-like oranges,
  dark apples) were excluded, so the training distribution is "cleaner" than reality.
* All decisions are AI-assisted; the error rate of the reviewer is unknown. A human audit of a
  random sample of ACCEPT images would quantify it (recommended before the final report).

Note: in the confusion table, R1 (rubric 1.0) rejections often have no `confused_with`
value; they appear as unspecified.

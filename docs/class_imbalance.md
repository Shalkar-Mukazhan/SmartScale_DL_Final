# Class Imbalance (Phase 4, strategy D)

## Why the dataset is imbalanced

After rubric 2.0 the Open Images pool gives only **103** eligible cucumber images (the whole
cucumber pool of 535 technical-PASS crops was reviewed; most "cucumbers" are zucchini, pickles,
slices or salads) and **276** oranges (whole pool reviewed). The other classes reach the cap of
300. Strategy D keeps the larger classes at 300 instead of reducing every class to 103:
reducing would throw away ~700 correctly labelled images and make every class estimate noisy.
No other source, no duplication, no synthetic images and no pre-split augmentation were used.

## Train split (weights are computed from train only)

| class | id | train | % of train | val | % of val | ratio to smallest | weight |
|---|---|---|---|---|---|---|---|
| apple | 0 | 240 | 23.46 | 60 | 23.44 | 2.93 | 0.853 |
| banana | 1 | 240 | 23.46 | 60 | 23.44 | 2.93 | 0.853 |
| orange | 2 | 221 | 21.60 | 55 | 21.48 | 2.70 | 0.926 |
| tomato | 3 | 240 | 23.46 | 60 | 23.44 | 2.93 | 0.853 |
| cucumber | 4 | 82 | 8.02 | 21 | 8.20 | 1.00 | 2.495 |

Imbalance ratio (max / min class in train) = 240 / 82 = **2.93**.

Weights: `weight_c = N_train / (K * N_train_c)`, N_train = 1023, K = 5
(`results/tables/class_weights.csv`). A class with average size gets weight 1.

## Weighted CrossEntropyLoss — what it does and what it does not do

`torch.nn.CrossEntropyLoss(weight=w)` multiplies the loss of each training example by the weight
of its true class (and, with the default `reduction="mean"`, divides by the sum of the weights in
the batch). A cucumber mistake therefore costs about 2.9 times more than an apple mistake, which
pushes the decision boundary away from the minority class and usually increases cucumber recall.

It is **not assumed to help**. Possible side effects:

* more false "cucumber" predictions (lower cucumber precision);
* changed output probabilities: weighting distorts calibration, which matters for this project
  because the confidence thresholds (APPROVED / MANUAL REVIEW) depend on calibrated scores;
* higher variance: 82 cucumber images get large gradients.

It will be treated as an **experimental factor**: train with and without weights (same seed,
same split) and compare macro-F1, per-class recall, ECE / NLL before and after temperature
scaling. Metrics must be reported per class and macro-averaged (accuracy alone hides the minority
class). The validation estimate for cucumber is uncertain (21 images; one error = 4.8 pp).

Alternatives (not applied, documented for comparison): weighted random sampling, focal loss,
logit adjustment. None changes the data itself.

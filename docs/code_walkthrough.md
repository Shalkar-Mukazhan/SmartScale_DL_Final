# Code Walkthrough — 45 Concepts for the Defence

Each entry: **what it is**, **where it is in the code**, **why we do it this way**.
Read in order; later entries build on earlier ones. Open the referenced function next to
the text. No numbers in this document are experimental results.

## A. Data and preprocessing

1. **Tensor** — a multi-dimensional array that PyTorch can move to the GPU and
   differentiate. An RGB image becomes a tensor of shape `[3, 224, 224]`, a batch
   `[32, 3, 224, 224]`. *Where:* `src/data.py` `ImageDataset.__getitem__`.
2. **Class mapping** — products are numbers 0–4 in a fixed order
   (`apple, banana, orange, tomato, cucumber`). The same order is stored in every checkpoint
   and checked when loading. *Where:* `src/utils.py` `load_class_names`, `CLASS_NAMES`;
   `src/train.py` `load_checkpoint`.
3. **Train / validation split by groups** — photos of the same source/author stay in one
   split, so the validation score is not inflated by near-copies. *Where:*
   `scripts/create_splits.py` (`--validate-only` re-checks it); hashes in `data/splits/splits.csv`.
4. **Letterbox resize** — the image is scaled so the long side is 224 px and padded with
   the ImageNet-mean colour (≈ 0 after normalisation), so a long cucumber is not squashed. *Where:* `src/data.py` `LetterboxResize`.
5. **ImageNet normalisation** — subtract mean, divide by standard deviation per colour
   channel, because ResNet-18 was pre-trained on images normalised this way. *Where:*
   `src/data.py` `build_eval_transform`.
6. **Data augmentation** — random flip, small rotation/shift/scale, brightness/contrast
   changes, **only for training**, so the model sees more varied images. *Where:*
   `src/data.py` `build_train_transform`; settings in `configs/*.yaml` → `augmentation`.
7. **One preprocessing for everything** — validation, test and the future webcam app use
   the same function, so there is no train/serve mismatch. *Where:* `src/data.py`
   `preprocess_image`; used by `src/inference.py` `Predictor.predict`.
8. **Dataset and DataLoader** — the Dataset returns one (image, label) pair; the
   DataLoader groups them into shuffled batches. *Where:* `src/data.py` `ImageDataset`,
   `make_loaders`.
9. **Seeds and reproducibility** — `set_seed` fixes Python/NumPy/PyTorch random numbers;
   the DataLoader gets its own `torch.Generator`, workers get `seed_worker`. MPS is still not
   bit-exact, so three seeds are averaged. *Where:* `src/utils.py` `set_seed`,
   `make_generator`, `seed_worker`.
10. **Class imbalance** — cucumber has about a third of the images of other classes.
    *Where:* `src/data.py` `class_weights_from_train`; discussed in `docs/class_imbalance.md`.

## B. Models

11. **Convolution block** — `Conv2d → BatchNorm → ReLU`; `bias=False` because BatchNorm
    already adds a shift. *Where:* `src/models.py` `conv_block`.
12. **Pooling and global average pooling** — max-pooling halves the resolution; the final
    adaptive average pool turns any feature map into one vector per image. *Where:*
    `src/models.py` `SmallCNN`.
13. **Dropout** — randomly zeroes features during training to reduce overfitting; off in
    `eval()` mode. *Where:* `SmallCNN` (`dropout` from the config); the ResNet-18 head is a
    plain linear layer without dropout (`build_resnet18`).
14. **Logits** — the 5 raw output numbers of the network before softmax. All later
    calibration is done on logits. *Where:* `SmallCNN.forward`, `src/train.py` `predict_logits`.
15. **Transfer learning / fine-tuning** — ResNet-18 starts from ImageNet weights, the last
    layer is replaced by a 5-class layer, all layers are trained. *Where:* `src/models.py`
    `build_resnet18`, `build_model`.
16. **`pretrained=False` at inference** — the architecture is built empty and our own
    trained weights are loaded, so nothing is downloaded. *Where:* `src/inference.py`
    `Predictor.__init__`, `src/evaluate.py` `run_test_inference`.
17. **Parameter count** — SmallCNN 390,181, ResNet-18 11,179,077 trainable parameters
    (unit-tested). *Where:* `src/utils.py` `count_parameters`, `tests/test_models_data.py`.

## C. Training

18. **Cross-entropy loss** — `-log(probability of the true class)`, averaged over the
    batch. *Where:* `src/train.py` `train_one_epoch`.
19. **Weighted cross-entropy (E3)** — mistakes on rare classes cost more. With
    mean reduction PyTorch divides by the **sum of the target weights**, so the epoch loss
    uses `loss_denominator`. *Where:* `src/train.py` `loss_denominator`, `train_one_epoch`;
    test `TestLossAggregation`.
20. **Unweighted validation loss** — the validation loss is always plain cross-entropy so
    E2 and E3 can be compared. *Where:* `src/train.py` `val_loss_from_logits`.
21. **Backpropagation and optimizer step** — `loss.backward()` computes gradients,
    `optimizer.step()` changes the weights, `zero_grad` clears them. *Where:*
    `train_one_epoch` (never called by the tests).
22. **AdamW** — Adam with decoupled weight decay (pulls weights towards 0). LR 1e-3 for the
    small CNN, 1e-4 for fine-tuning ResNet. *Where:* `src/train.py` `train_run`; `docs/training_protocol.md`.
23. **`train()` vs `eval()` and `no_grad` / `inference_mode`** — `eval()` switches off
    dropout and freezes BatchNorm statistics; `no_grad`/`inference_mode` stop gradient
    bookkeeping. *Where:* `predict_logits`, `Predictor.predict`.
24. **Macro-F1 and early stopping** — the best epoch is chosen by validation macro-F1
    (each class counts equally); training stops after 5 epochs without improvement.
    *Where:* `train_run`, `history.csv` column `is_best`.
25. **Checkpoint and safe loading** — only tensors, numbers, text and lists are saved;
    `torch.load(weights_only=True)` cannot run hidden code from a file. *Where:*
    `src/train.py` `load_checkpoint`; test `test_completed_orchestration_without_training`.
26. **Run bookkeeping and restart** — preflight first; failed/interrupted attempts are moved
    to `_attempts`, completed runs are skipped, never overwritten. *Where:* `train_run`,
    `archive_previous_attempt`, `run_status`.
27. **Fixed-schema experiment log** — 26 fixed columns, append-only; unknown fields refused.
    *Where:* `EXPERIMENT_LOG_COLUMNS`, `append_experiment_log`, `read_experiment_log`.
28. **Exit codes** — 0 = everything completed, 1 = blocked/failed, so scripts and CI can
    detect failure. *Where:* `src/train.py` `main`, `scripts/run_experiments.py` `main`.
29. **Single experiment list** — E1, E2, E3 × seeds 42/123/2026 = 9 runs, from one list.
    *Where:* `configs/evaluation.yaml` `experiments`, `src/train.py` `planned_runs`.

## D. Test-set protection

30. **One validator** — every rule for the smartphone test set lives in one function, used
    at export, freeze, preflight and final inference. *Where:* `src/testset.py`
    `validate_manifest`, `TestSetError`.
31. **SHA-256 hashes** — a fingerprint of a file; any changed byte changes it. Used for
    freeze checks and train/test overlap. *Where:* `src/utils.py` `sha256_file`,
    `src/testset.py` `train_val_hashes`, `freeze_test_set`.
32. **Path safety** — no absolute paths, no `..`, no symlinks leaving the folder, class
    folder = label. *Where:* `src/testset.py` `check_path`.
33. **2 × 2 matched design** — every object in conditions A–D, `object_id` format and one
    product per object. *Where:* `src/testset.py` `check_objects`, `CONDITIONS`.
34. **Git freeze verification** — commit exists, contains the files, nothing changed,
    reachable from a live remote branch, publicly visible. *Where:* `src/preflight.py`
    `check_git_publication`, `remote_heads`, `github_commit_is_public`.
35. **Atomic write** — write to a temporary file, then `os.replace`; an interruption never
    leaves a half-written file. *Where:* `src/testset.py` `_atomic_write_text`,
    `src/evaluate.py` `atomic_csv`.
36. **Anonymised export** — orientation applied, sRGB, new JPEG without EXIF/GPS, final
    hash recorded; originals untouched. *Where:* `scripts/prepare_phone_test.py`
    `to_public_jpeg`, `metadata_problems`, `export`.

## E. Evaluation

37. **Softmax and confidence** — softmax turns logits into probabilities summing to 1;
    confidence = the largest probability. *Where:* `src/calibration.py` `softmax`.
38. **Calibration, ECE and NLL** — a calibrated model that says 0.8 is right 80 % of the
    time. ECE: bin by confidence, average |accuracy − confidence| weighted by bin size.
    NLL: average −log p(true class). *Where:* `reliability_table`,
    `expected_calibration_error`, `nll`.
39. **Temperature scaling** — divide logits by one number T > 0 fitted on **validation**
    by minimising NLL; the predicted class cannot change. *Where:* `fit_temperature`,
    `src/evaluate.py` `freeze_evaluation` (`calibration_changed_predictions` must be 0).
40. **Selective prediction** — accept only if calibrated confidence ≥ threshold, else
    manual review. Coverage = accepted share; selective accuracy = accuracy on accepted.
    The threshold is chosen on validation (≥ 90 % accuracy with ≥ 30 accepted, fallback 0.80).
    *Where:* `src/selective.py` `selective_metrics`, `select_threshold`.
41. **Freeze → test → report separation** — settings are fixed before the test set is
    looked at; the test is run once; every number is recomputed from saved CSVs. *Where:*
    `src/evaluate.py` `freeze_evaluation`, `run_test_inference`, `report`,
    `load_and_check_predictions`.
42. **Mean ± sample SD over seeds** — each metric per seed, then mean and SD (n − 1).
    *Where:* `src/metrics.py` `mean_std_across_seeds`.
43. **Bootstrap confidence intervals** — resample test photos (or objects) with
    replacement 10,000 times, recompute the difference, take the 2.5 % and 97.5 %
    percentiles. Paired (same photos for E1 and E2), independent (validation vs test domain
    drop), cluster/object-level (all photos of an object together). Reported in percentage
    points. *Where:* `src/bootstrap.py` `paired_bootstrap_difference`,
    `domain_drop_bootstrap`, `cluster_bootstrap_difference`, `condition_difference_bootstrap`.

## F. Application

44. **Business rule (SIMULATED)** — low confidence → MANUAL_REVIEW; prediction = selected
    → APPROVED; else PRODUCT_MISMATCH. Honest purchase + 4 substitutions per photo; the
    manual review is assumed correct; seeds averaged, not added. *Where:* `src/business.py`
    `verify`, `build_scenarios`, `simulate_transactions`, `summarize_over_seeds`.
45. **Shared inference with latency** — one class used by the CLI and the future webcam
    app: frozen T and threshold, same preprocessing, `inference_mode`, GPU synchronisation
    before reading the clock (GPU work is asynchronous). *Where:* `src/inference.py`
    `Predictor.predict`, `Predictor._sync`, `Predictor.from_freeze`.

## How the tests prove the code works (without training)

`python -m unittest discover -s tests -t . -v` — 72 tests on synthetic data in temporary
folders: validator rules and git checks (`tests/test_testset.py`), log/loss/checkpoint/
inference (`tests/test_train_inference.py`), business, calibration, the full report and
the iPhone export (`tests/test_report_phone.py`), metrics/models/data
(`tests/test_evaluation.py`, `tests/test_models_data.py`). Training is replaced by fakes;
`optimizer.step()` is never called and no weights are downloaded.

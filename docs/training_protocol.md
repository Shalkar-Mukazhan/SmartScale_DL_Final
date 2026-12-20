# Training Protocol

Code: `src/train.py`, `scripts/run_experiments.py`; configs in `configs/`.
**Status (2026-12-20): implemented, not executed.** Training is blocked by the
preflight until the smartphone test set is frozen.

## Experiment matrix

| ID | Config | Model | Init | Loss | Optimizer | LR | Seeds | Role |
|---|---|---|---|---|---|---|---|---|
| E1 | `cnn_baseline.yaml` | SmallCNN | random | cross-entropy | AdamW | 1e-3 | 42, 123, 2026 | primary |
| E2 | `resnet18.yaml` | ResNet-18 | ImageNet | cross-entropy | AdamW | 1e-4 | 42, 123, 2026 | primary |
| E3 | `resnet18_weighted.yaml` | ResNet-18 | ImageNet | weighted cross-entropy | AdamW | 1e-4 | 42, 123, 2026 | supplementary |

Common: batch size 32, weight decay 1e-4, max 20 epochs, early stopping patience 5 on
validation macro-F1, image size 224 (letterbox), identical augmentation, ImageNet
normalization, `num_workers 0`, device MPS → CUDA → CPU. No learning-rate scheduler
(kept simple; identical for all runs).

## Loss functions

Cross-entropy for one image with logits `z` and true class `y`:

$$\mathcal{L} = -\log \frac{e^{z_y}}{\sum_{k=1}^{5} e^{z_k}}$$

Weighted (E3), PyTorch mean reduction over a batch of n images:

$$\mathcal{L}_w = \frac{\sum_i w_{y_i}\,(-\log p_{i,y_i})}{\sum_i w_{y_i}}, \qquad
w_c = \frac{N_{train}}{K\,N_{train,c}}$$

computed from the training labels only: apple, banana, tomato 0.8525; orange 0.9258;
cucumber 2.4951. The validation loss is always reported **unweighted**, so E2 and E3
are comparable.

## AdamW

Adam keeps running averages of the gradient (m) and squared gradient (v) per parameter
and updates `θ ← θ − lr · m̂ / (√v̂ + ε)`; AdamW applies weight decay directly to the
weights (`θ ← θ − lr · λ θ`), decoupled from the gradient.

## One run

1. **Preflight first** (`src/preflight.py`). If the test set is not frozen and published,
   the run stops before any folder is moved or file written.
2. A previous failed/interrupted attempt is moved to `results/runs/_attempts/`
   (checkpoint to `weights/_attempts/`); a completed run is skipped, never overwritten.
3. `set_seed(seed)`; DataLoader shuffling uses its own `torch.Generator(seed)`.
4. Each epoch: one augmented training pass; validation logits; validation loss
   (**always unweighted**, so E2 and E3 are comparable), accuracy, macro-F1, per-class
   P/R/F1, epoch time. `history.csv` gets a row with `is_best`.
5. Validation macro-F1 improved → save `weights/<run_id>.pt` (model weights, config,
   seed, epoch, class names, PyTorch version as text).
6. Stop after 5 epochs without improvement or after 20 epochs.
7. Reload the best checkpoint with the **safe loader** (`torch.load(weights_only=True)`,
   class mapping checked) and save `val_predictions.csv`
   (`image_id, true_id, true_label, logit_<class>×5`).

### Epoch loss with class weights

`nn.CrossEntropyLoss(weight=w)` with mean reduction divides by the **sum of the target
weights in the batch**, not by the batch size. `loss_denominator()` returns that sum
(or the batch size without weights); the epoch loss is
`Σ batch_loss·denominator / Σ denominator`, which equals the loss over all training
images at once (unit test with uneven last batch).

## Outputs per run (`results/runs/<run_id>/`)

| File | Content |
|---|---|
| `config.yaml` | copy of the configuration + seed |
| `history.csv` | per epoch: train loss/acc, val loss/acc/macro-F1, per-class P/R/F1, seconds, is_best |
| `val_predictions.csv` | validation logits of the best checkpoint |
| `status.json` | running / completed / failed / interrupted, timings, best epoch |
| `error.txt` | traceback if failed (project path replaced by `<project>`, home by `~`) |

### Experiment log (`results/runs/experiment_log.csv`)

Append-only, one row per attempt, **fixed columns** `EXPERIMENT_LOG_COLUMNS` in
`src/train.py` (26 fields: run id, experiment, model, seed, start/end time, status,
optimizer, LR, weight decay, batch size, loss, class weights, trainable parameters, max
epochs, epochs run, best epoch, best val macro-F1/accuracy, total and mean epoch time,
device, hardware, PyTorch version, checkpoint, failure reason). Missing values are empty;
unknown fields or a file with another header are refused, so `pd.read_csv` never shifts
columns. Failed and interrupted attempts stay in the log.

## Exit codes and restarting

`python -m src.train` and `scripts/run_experiments.py` exit with code 1 if the preflight
blocks or any run fails/is interrupted, 0 only if every run is completed. The planned runs
come from one list (`experiments:` in `configs/evaluation.yaml`). Re-running the command
skips completed runs and restarts the others from epoch 1 after archiving them
(`--force` re-trains a completed run after archiving it). Nothing is deleted.

## Reproducibility limitations

* MPS kernels are not guaranteed to be bit-wise deterministic (PyTorch does not
  support `torch.use_deterministic_algorithms(True)` for all MPS operations), so
  re-running the same seed can give slightly different numbers. Three seeds are used and
  the spread is reported.
* Results can differ between PyTorch versions and devices (MPS vs CUDA vs CPU).
* Training accuracy is measured on augmented images while the weights change; it is only
  indicative.

## Commands (run only after the test set is frozen)

```bash
source .venv/bin/activate
python scripts/run_experiments.py --dry-run          # plan + preflight status
python -m src.train --config configs/cnn_baseline.yaml --seed 42      # single run
python -m src.train --config configs/resnet18.yaml --seed 42
python -m src.train --config configs/resnet18_weighted.yaml --seed 42
python scripts/run_experiments.py                    # all 9 runs (resumable)
python scripts/run_experiments.py --only E1 E2       # primary experiments only
```

Training never evaluates the smartphone test set.

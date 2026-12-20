"""Train one model with one seed (one "run").

Usage (blocked until the smartphone test set is frozen AND published):
    python -m src.train --config configs/resnet18.yaml --seed 42

What one run does:
  1. preflight (src/preflight.py) - BEFORE anything is moved or written;
  2. seeds everything, builds loaders, model, loss and AdamW optimizer;
  3. trains for at most `max_epochs`, evaluating on validation after every epoch;
  4. keeps the checkpoint with the highest validation macro-F1 (weights/<run_id>.pt);
  5. stops early if validation macro-F1 has not improved for `patience` epochs;
  6. saves history.csv, config.yaml, val_predictions.csv (logits of the best checkpoint)
     and status.json in results/runs/<run_id>/, and appends one row with a FIXED set of
     columns to results/runs/experiment_log.csv - also for failed or interrupted runs.

The smartphone test set is NOT evaluated here (see src/evaluate.py).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.data import class_weights_from_train, make_loaders
from src.metrics import classification_metrics
from src.models import build_model
from src.preflight import check_test_freeze
from src.utils import (CLASS_NAMES, ROOT, count_parameters, get_device, hardware_info,
                       load_yaml, relative, set_seed, timestamp)

RUNS_DIR = ROOT / "results" / "runs"
WEIGHTS_DIR = ROOT / "weights"

# Every row of experiment_log.csv has exactly these columns in this order.
# Missing values are written as empty fields, so the CSV never shifts.
EXPERIMENT_LOG_COLUMNS = [
    "run_id", "experiment_id", "model", "pretrained", "seed", "optimizer", "learning_rate",
    "weight_decay", "batch_size", "loss", "class_weights", "max_epochs", "patience", "hardware",
    "trainable_parameters", "started_at", "finished_at", "status", "failure_reason",
    "epochs_run", "best_epoch", "best_val_macro_f1", "best_val_accuracy", "checkpoint",
    "total_seconds", "mean_epoch_seconds"]


def experiment_log_path() -> Path:
    return RUNS_DIR / "experiment_log.csv"


# ---------------------------------------------------------------------------
# One epoch of training / one pass of evaluation
# ---------------------------------------------------------------------------
def loss_denominator(criterion: nn.CrossEntropyLoss, labels: torch.Tensor) -> float:
    """What CrossEntropyLoss(reduction='mean') divides by for this batch.

    Unweighted: the number of images. Weighted: the SUM of the weights of the true
    classes, so the epoch average must weight each batch loss by this sum.
    """
    if criterion.weight is None:
        return float(len(labels))
    return float(criterion.weight[labels].sum().item())


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    """One pass over the training data with weight updates. Returns (mean loss, accuracy).

    Mean loss = sum_b(loss_b * denominator_b) / sum_b(denominator_b), which equals the
    loss of the whole epoch computed in one go (also for the weighted loss of E3).
    Accuracy is measured on augmented images while the weights change: only indicative.
    """
    model.train()                                   # dropout on, BatchNorm uses batch statistics
    total_loss, total_weight, correct, n = 0.0, 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()                       # clear gradients of the previous step
        logits = model(images)                      # forward pass -> raw logits
        loss = criterion(logits, labels)            # softmax + negative log-likelihood inside
        loss.backward()                             # backpropagation: compute gradients
        optimizer.step()                            # update the weights
        weight = loss_denominator(criterion, labels)
        total_loss += loss.item() * weight
        total_weight += weight
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += len(labels)
    return total_loss / total_weight, correct / n


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Raw logits and true labels for every image of a loader (no gradients, no updates)."""
    model.eval()                                    # dropout off, BatchNorm uses running statistics
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def val_loss_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    """UNWEIGHTED cross-entropy on validation (comparable across E1, E2 and E3)."""
    return float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)))


def load_checkpoint(path, device="cpu") -> dict:
    """Load one of OUR checkpoints with PyTorch's safe loader (weights_only=True:
    only tensors and plain Python types, no arbitrary code)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("class_names") != CLASS_NAMES:
        raise ValueError(f"checkpoint {relative(path)} has a different class mapping")
    return ckpt


# ---------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------
def run_id_of(cfg: dict, seed: int) -> str:
    return f"{cfg['experiment_id']}_{cfg['model']['name']}_seed{seed}"


def run_status(run_id: str) -> str:
    status_file = RUNS_DIR / run_id / "status.json"
    if not status_file.exists():
        return "not_started"
    return json.loads(status_file.read_text())["status"]


def archive_previous_attempt(run_id: str) -> None:
    """Move files of an earlier attempt to results/runs/_attempts/ (never delete)."""
    stamp = timestamp().replace(":", "")
    run_dir, ckpt = RUNS_DIR / run_id, WEIGHTS_DIR / f"{run_id}.pt"
    if run_dir.exists():
        (RUNS_DIR / "_attempts").mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(RUNS_DIR / "_attempts" / f"{run_id}_{stamp}"))
    if ckpt.exists():
        (WEIGHTS_DIR / "_attempts").mkdir(parents=True, exist_ok=True)
        shutil.move(str(ckpt), str(WEIGHTS_DIR / "_attempts" / f"{run_id}_{stamp}.pt"))


def public_text(text: str) -> str:
    """Remove the local project path and home folder from messages written to logs."""
    return text.replace(str(ROOT), "<project>").replace(str(Path.home()), "~")


def append_experiment_log(row: dict) -> None:
    """Append one row with the fixed schema (unknown keys are refused, missing = empty)."""
    unknown = set(row) - set(EXPERIMENT_LOG_COLUMNS)
    if unknown:
        raise ValueError(f"unknown experiment-log fields: {sorted(unknown)}")
    path = experiment_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if header != EXPERIMENT_LOG_COLUMNS:
            raise ValueError(f"{relative(path)} has an old/different header; move it aside first")
    frame = pd.DataFrame([{c: row.get(c, "") for c in EXPERIMENT_LOG_COLUMNS}],
                         columns=EXPERIMENT_LOG_COLUMNS)
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def read_experiment_log() -> pd.DataFrame:
    return pd.read_csv(experiment_log_path(), dtype={"run_id": str, "experiment_id": str})


# ---------------------------------------------------------------------------
# One complete run
# ---------------------------------------------------------------------------
def train_run(cfg: dict, seed: int, force: bool = False) -> str:
    """Train one (experiment, seed) combination. Returns the final run status."""
    run_id = run_id_of(cfg, seed)
    status = run_status(run_id)
    if status == "completed" and not force:
        print(f"[skip] {run_id} is already completed")
        return "skipped_completed"

    check_test_freeze()                             # FIRST: raises PreflightError -> nothing changes

    if status != "not_started":
        archive_previous_attempt(run_id)            # keep the old attempt, start cleanly
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = WEIGHTS_DIR / f"{run_id}.pt"
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": seed}, sort_keys=False))

    set_seed(seed)
    device = get_device(cfg["training"]["device"])
    tr = cfg["training"]
    log = {"run_id": run_id, "experiment_id": cfg["experiment_id"], "model": cfg["model"]["name"],
           "pretrained": cfg["model"]["pretrained"], "seed": seed, "optimizer": tr["optimizer"],
           "learning_rate": tr["learning_rate"], "weight_decay": tr["weight_decay"],
           "batch_size": tr["batch_size"], "loss": tr["loss"], "max_epochs": tr["max_epochs"],
           "patience": tr["patience"], "hardware": hardware_info(device), "started_at": timestamp(),
           "status": "interrupted"}             # overwritten below unless the run is cut off
    _write_status(run_dir, "running")
    start = time.time()
    history = []
    try:
        train_loader, val_loader = make_loaders(cfg, seed)
        model = build_model(cfg["model"]["name"], cfg["model"]["pretrained"],
                            cfg["model"].get("dropout", 0.3)).to(device)
        log["trainable_parameters"] = count_parameters(model)[1]

        weights = None
        if tr["loss"] == "weighted_cross_entropy":
            weights = class_weights_from_train(train_loader.dataset.labels)   # training data only
            log["class_weights"] = json.dumps([round(w, 4) for w in weights.tolist()])
            weights = weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"],
                                      weight_decay=tr["weight_decay"])

        best_f1, best_epoch, epochs_without_improvement = -1.0, 0, 0
        for epoch in range(1, tr["max_epochs"] + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_logits, val_labels = predict_logits(model, val_loader, device)
            m = classification_metrics(val_labels, val_logits.argmax(axis=1))
            row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                   "val_loss": val_loss_from_logits(val_logits, val_labels),
                   "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
                   **{k: v for k, v in m.items() if k.split("_")[0] in ("precision", "recall", "f1")},
                   "epoch_seconds": time.time() - t0, "is_best": False}
            improved = m["macro_f1"] > best_f1
            if improved:                            # save the best model so far
                best_f1, best_epoch, epochs_without_improvement = m["macro_f1"], epoch, 0
                row["is_best"] = True
                torch.save({"model_state_dict": model.state_dict(), "config": cfg, "seed": seed,
                            "epoch": epoch, "val_macro_f1": best_f1, "class_names": CLASS_NAMES,
                            "torch_version": str(torch.__version__)}, ckpt_path)
            else:
                epochs_without_improvement += 1
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            print(f"{run_id} epoch {epoch:2d}  train_loss {train_loss:.4f}  "
                  f"val_loss {row['val_loss']:.4f}  val_acc {m['accuracy']:.3f}  "
                  f"val_macroF1 {m['macro_f1']:.3f}{'  *' if improved else ''}  "
                  f"({row['epoch_seconds']:.0f}s)")
            if epochs_without_improvement >= tr["patience"]:
                print(f"early stopping after epoch {epoch} (best epoch {best_epoch})")
                break

        # Validation logits of the BEST checkpoint: used later for temperature scaling
        # and threshold selection (validation data only).
        model.load_state_dict(load_checkpoint(ckpt_path, device)["model_state_dict"])
        val_logits, val_labels = predict_logits(model, val_loader, device)
        save_val_predictions(run_dir, val_loader.dataset.image_ids, val_labels, val_logits)

        log.update(status="completed", failure_reason="", best_epoch=best_epoch,
                   best_val_macro_f1=best_f1,
                   best_val_accuracy=history[best_epoch - 1]["val_accuracy"],
                   checkpoint=relative(ckpt_path))
    except KeyboardInterrupt:
        log.update(status="interrupted", failure_reason="KeyboardInterrupt")
    except Exception as e:                          # record the failure; other runs can continue
        log.update(status="failed", failure_reason=public_text(f"{type(e).__name__}: {e}"))
        (run_dir / "error.txt").write_text(public_text(traceback.format_exc()))
    finally:
        total = time.time() - start
        log.update(epochs_run=len(history), total_seconds=round(total, 1), finished_at=timestamp(),
                   mean_epoch_seconds=round(total / len(history), 1) if history else "")
        _write_status(run_dir, log["status"], log)
        append_experiment_log(log)
    if log["status"] == "interrupted":
        raise KeyboardInterrupt
    return log["status"]


def save_val_predictions(run_dir, image_ids, labels, logits) -> None:
    df = pd.DataFrame({"image_id": image_ids, "true_id": labels,
                       "true_label": [CLASS_NAMES[i] for i in labels]})
    for c, name in enumerate(CLASS_NAMES):
        df[f"logit_{name}"] = logits[:, c]
    df.to_csv(run_dir / "val_predictions.csv", index=False)


def _write_status(run_dir, status: str, extra: dict | None = None) -> None:
    info = {**(extra or {}), "status": status, "updated_at": timestamp()}
    (run_dir / "status.json").write_text(json.dumps(info, indent=2, default=str))


def main() -> int:
    ap = argparse.ArgumentParser(description="Train one model with one seed.")
    ap.add_argument("--config", required=True, help="e.g. configs/resnet18.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--force", action="store_true", help="re-train even if completed")
    args = ap.parse_args()
    status = train_run(load_yaml(args.config), args.seed, force=args.force)
    return 0 if status in ("completed", "skipped_completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())


def planned_runs(eval_config: str = "configs/evaluation.yaml") -> list[tuple[dict, int]]:
    """(config, seed) for every planned run, from the single list in configs/evaluation.yaml."""
    runs = []
    for path in load_yaml(eval_config)["experiments"]:
        cfg = load_yaml(path)
        runs += [(cfg, seed) for seed in cfg["seeds"]]
    return runs

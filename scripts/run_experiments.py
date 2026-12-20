"""Run all planned experiments (list in configs/evaluation.yaml: E1, E2, E3 x seeds 42, 123, 2026).

    python scripts/run_experiments.py --dry-run        # only show the plan and statuses
    python scripts/run_experiments.py                  # train everything not yet completed
    python scripts/run_experiments.py --only E2        # one experiment

Order: the primary comparison first, interleaved by seed (E1 s42, E2 s42, E1 s123, ...), then
the supplementary E3 - so complete E1/E2 pairs exist as early as possible. After every run the
remaining time is ESTIMATED from the measured epoch times in experiment_log.csv (nothing is
estimated before a model has been trained at least once).

Completed runs are skipped, interrupted/failed ones are archived and restarted, so the
command can simply be repeated after an interruption. Training requires the frozen
smartphone test set (src/preflight.py). The test set is NOT evaluated here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # make `src` importable

from src.preflight import PreflightError, check_test_freeze       # noqa: E402
from src.train import (experiment_log_path, planned_runs, read_experiment_log, run_id_of,   # noqa: E402
                       run_status, train_run)
from src.utils import load_yaml                                     # noqa: E402


def priority_order(runs: list, primary: list[str]) -> list:
    """Primary experiments interleaved by seed, then the others (stable within groups)."""
    first = [r for r in runs if r[0]["experiment_id"] in primary]
    rest = [r for r in runs if r[0]["experiment_id"] not in primary]
    seeds = sorted({s for _, s in first}, key=[s for _, s in first].index)
    first = [r for s in seeds for e in primary for r in first if r[1] == s and r[0]["experiment_id"] == e]
    return first + rest


def estimate_remaining(log, pending: list) -> str:
    """Remaining time from MEASURED epoch times (per model type); never guessed."""
    if log is None or log.empty or "mean_epoch_seconds" not in log:
        return "remaining time: unknown until the first run has finished"
    done = log[log.status == "completed"].copy()
    done["mean_epoch_seconds"] = done.mean_epoch_seconds.astype(float)
    typical, upper, unknown = 0.0, 0.0, []
    for cfg, _ in pending:
        d = done[done.model == cfg["model"]["name"]]
        if d.empty:
            unknown.append(cfg["experiment_id"])
            continue
        sec = d.mean_epoch_seconds.mean()
        typical += sec * d.epochs_run.astype(float).mean()
        upper += sec * cfg["training"]["max_epochs"]
    text = (f"remaining ({len(pending)} runs): about {typical / 60:.0f} min (measured mean epochs), "
            f"at most {upper / 60:.0f} min (max_epochs)")
    if unknown:
        text += f"; not estimated yet for {sorted(set(unknown))} (no measured run of that model)"
    return text


def free_device_memory() -> None:
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan, do not train")
    ap.add_argument("--only", nargs="*", help="experiment ids, e.g. E1 E2")
    args = ap.parse_args()

    primary = load_yaml("configs/evaluation.yaml").get("primary_comparison", ["E1", "E2"])
    runs = priority_order([(c, s) for c, s in planned_runs()
                           if not args.only or c["experiment_id"] in args.only], primary)
    print(f"{'run_id':40s} {'model':10s} {'loss':24s} {'lr':>8s}  status")
    for cfg, seed in runs:
        tr = cfg["training"]
        print(f"{run_id_of(cfg, seed):40s} {cfg['model']['name']:10s} {tr['loss']:24s} "
              f"{tr['learning_rate']:8g}  {run_status(run_id_of(cfg, seed))}")
    try:
        check_test_freeze()
        print("\npreflight: PASS")
    except PreflightError as e:
        print(f"\npreflight: BLOCKED\n{e}")
        if not args.dry_run:
            return 1
    if args.dry_run:
        return 0

    results = {}
    for k, (c, s) in enumerate(runs):
        results[run_id_of(c, s)] = train_run(c, s)
        free_device_memory()
        pending = [r for r in runs[k + 1:] if run_status(run_id_of(*r)) != "completed"]
        log = read_experiment_log() if experiment_log_path().exists() else None
        print(estimate_remaining(log, pending))
    print("\nsummary:", results)
    failed = [r for r, status in results.items() if status not in ("completed", "skipped_completed")]
    if failed:
        print(f"FAILED runs: {failed} (see results/runs/<run_id>/error.txt)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

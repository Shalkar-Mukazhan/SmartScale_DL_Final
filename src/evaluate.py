"""Evaluation framework. Three deliberate, separate steps:

  1. freeze   - after ALL planned training runs: checks runs, checkpoints, configs and
                validation predictions; fits one temperature and chooses one threshold per
                run on VALIDATION predictions only; writes results/frozen/evaluation_freeze.json.
  2. test     - the final smartphone evaluation, only with --i-confirm-final-evaluation.
                Validates every checkpoint and the frozen test set BEFORE the first image,
                writes results/predictions/test_<run_id>.csv atomically, never overwrites.
                --resume-missing continues an interrupted evaluation (missing runs only).
  3. report   - every metric, table and figure from the saved prediction files only.

Usage (later, not now):
    python -m src.evaluate freeze
    python -m src.evaluate test --i-confirm-final-evaluation
    python -m src.evaluate report
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import plots
from src.bootstrap import (cluster_bootstrap_difference, condition_difference_bootstrap,
                           domain_drop_bootstrap, paired_bootstrap_difference)
from src.business import build_scenarios, load_prices, simulate_transactions, summarize, summarize_over_seeds
from src.calibration import (calibration_summary, fit_temperature, reliability_table, softmax)
from src.data import ImageDataset, build_eval_transform, load_split
from src.metrics import (classification_metrics, confusion_matrix, mean_std_across_seeds)
from src.models import build_model
from src.selective import coverage_accuracy_curve, select_threshold, selective_metrics
from src.testset import (condition_of, matched_series_mask, object_grouping_valid, read_manifest,
                         validate_frozen_test_set)
import src.train as train_module                  # RUNS_DIR/WEIGHTS_DIR read at call time (tests patch them)
from src.train import load_checkpoint, planned_runs, predict_logits, run_id_of, run_status
from src.utils import CLASS_NAMES, ROOT, get_device, load_yaml, relative, sha256_file, timestamp

EVAL_CONFIG = "configs/evaluation.yaml"
META_COLUMNS = ["object_id", "lighting", "packaging", "background", "angle", "condition"]
OPTIONAL_META = ["composition", "series_id"]            # revised design (2026-12-20)
ID_DTYPES = {"image_id": str, "object_id": str, "experiment_id": str, "run_id": str}
SIMILAR_PAIRS = {frozenset(p) for p in [("orange", "tomato"), ("apple", "tomato"),
                                        ("apple", "orange"), ("banana", "cucumber")]}


def output_dirs(root: Path = ROOT) -> dict[str, Path]:
    return {"freeze": root / "results" / "frozen" / "evaluation_freeze.json",
            "pred": root / "results" / "predictions",
            "tables": root / "results" / "tables" / "evaluation",
            "figures": root / "results" / "figures" / "evaluation",
            "gallery": root / "results" / "error_gallery"}


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file and rename, so an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=ID_DTYPES)                       # ids stay strings ('01')


# ---------------------------------------------------------------------------
# Prediction export (one row per image, everything needed to recompute metrics)
# ---------------------------------------------------------------------------
def build_prediction_frame(image_ids, labels, logits, temperature: float, threshold: float,
                           experiment_id: str, model_name: str, seed: int,
                           meta: pd.DataFrame | None = None) -> pd.DataFrame:
    labels, logits = np.asarray(labels), np.asarray(logits, dtype=np.float64)
    raw, cal = softmax(logits), softmax(logits, temperature)
    pred = logits.argmax(axis=1)
    df = pd.DataFrame({"image_id": list(image_ids), "experiment_id": experiment_id,
                       "model": model_name, "seed": seed,
                       "true_label": [CLASS_NAMES[i] for i in labels], "true_id": labels,
                       "predicted_label": [CLASS_NAMES[i] for i in pred], "predicted_id": pred})
    for prefix, values in [("logit", logits), ("prob_raw", raw), ("prob_cal", cal)]:
        for c, name in enumerate(CLASS_NAMES):
            df[f"{prefix}_{name}"] = values[:, c]
    df["raw_confidence"] = raw.max(axis=1)
    df["calibrated_confidence"] = cal.max(axis=1)
    df["temperature"] = temperature
    df["threshold"] = threshold
    df["accepted"] = df.calibrated_confidence >= threshold          # False -> MANUAL_REVIEW
    if meta is not None:
        df = df.merge(meta, on="image_id", how="left")
    return df


def logits_of(pred: pd.DataFrame) -> np.ndarray:
    return pred[[f"logit_{n}" for n in CLASS_NAMES]].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Step 1: freeze temperatures and thresholds (validation only)
# ---------------------------------------------------------------------------
def check_run_for_freeze(cfg: dict, seed: int, val_ids: pd.DataFrame) -> list[str]:
    """Problems of one completed run (checkpoint, config, validation predictions)."""
    run_id = run_id_of(cfg, seed)
    problems = []
    if run_status(run_id) != "completed":
        return [f"{run_id}: not completed"]
    if seed not in cfg["seeds"]:
        problems.append(f"{run_id}: seed not in the planned seeds {cfg['seeds']}")
    ckpt_path = train_module.WEIGHTS_DIR / f"{run_id}.pt"
    if not ckpt_path.exists():
        return problems + [f"{run_id}: checkpoint missing"]
    try:
        ckpt = load_checkpoint(ckpt_path)
    except Exception as e:                                         # noqa: BLE001
        return problems + [f"{run_id}: checkpoint cannot be loaded ({type(e).__name__}: {e})"]
    if ckpt.get("seed") != seed:
        problems.append(f"{run_id}: checkpoint seed {ckpt.get('seed')} != {seed}")
    if ckpt.get("config") != cfg:
        problems.append(f"{run_id}: checkpoint config differs from {cfg['experiment_id']} config file")
    used = load_yaml(train_module.RUNS_DIR / run_id / "config.yaml")
    if {k: v for k, v in used.items() if k != "seed"} != cfg:
        problems.append(f"{run_id}: results/runs config.yaml differs from the config file")
    val_file = train_module.RUNS_DIR / run_id / "val_predictions.csv"
    if not val_file.exists():
        return problems + [f"{run_id}: val_predictions.csv missing"]
    val = pd.read_csv(val_file, dtype={"image_id": str})
    merged = val.merge(val_ids, on="image_id", how="outer", indicator=True)
    if len(val) != len(val_ids) or (merged._merge != "both").any():
        problems.append(f"{run_id}: validation image ids differ from splits.csv")
    elif (merged.true_id != merged.class_id).any():
        problems.append(f"{run_id}: validation labels differ from splits.csv")
    return problems


def freeze_evaluation(eval_cfg: dict, root: Path = ROOT) -> dict:
    dirs = output_dirs(root)
    if dirs["freeze"].exists():
        raise SystemExit(f"{relative(dirs['freeze'])} already exists; the freeze is final.")
    val_ids = load_split("val")[["image_id", "class_id"]].astype({"image_id": str})
    runs = planned_runs(EVAL_CONFIG)
    problems = [p for cfg, seed in runs for p in check_run_for_freeze(cfg, seed, val_ids)]
    if problems:
        raise SystemExit("evaluation freeze refused:\n  - " + "\n  - ".join(problems))

    rule = eval_cfg["threshold_rule"]
    test_manifest = root / "data" / "test_public" / "test_manifest.csv"
    freeze = {"created_at": timestamp(), "ece_bins": eval_cfg["ece_bins"], "threshold_rule": rule,
              "evaluation_config_sha256": sha256_file(root / EVAL_CONFIG),
              "class_names": CLASS_NAMES,
              "test_manifest_sha256": sha256_file(test_manifest) if test_manifest.exists() else "",
              "runs": {}}
    for cfg, seed in runs:
        run_id = run_id_of(cfg, seed)
        val = pd.read_csv(train_module.RUNS_DIR / run_id / "val_predictions.csv", dtype={"image_id": str})
        logits, labels = logits_of(val), val.true_id.to_numpy()
        temperature = fit_temperature(logits, labels)                 # validation only
        cal = softmax(logits, temperature)
        chosen = select_threshold(cal.max(axis=1), cal.argmax(axis=1) == labels,
                                  rule["min_selective_accuracy"], rule["min_accepted"],
                                  rule["grid_step"], rule["fallback_threshold"])
        ckpt = train_module.WEIGHTS_DIR / f"{run_id}.pt"
        freeze["runs"][run_id] = {
            "experiment_id": cfg["experiment_id"], "model": cfg["model"]["name"], "seed": seed,
            "config": cfg, "checkpoint": relative(ckpt), "checkpoint_sha256": sha256_file(ckpt),
            "temperature": temperature, "threshold": chosen["threshold"],
            "threshold_target_achieved": chosen["target_achieved"],
            "val_coverage": chosen["coverage"], "val_selective_accuracy": chosen["selective_accuracy"],
            **{f"val_{k}": v for k, v in calibration_summary(logits, labels, temperature,
                                                             eval_cfg["ece_bins"]).items()
               if k != "temperature"}}
        atomic_csv(build_prediction_frame(val.image_id, labels, logits, temperature, chosen["threshold"],
                                          cfg["experiment_id"], cfg["model"]["name"], seed),
                   dirs["pred"] / f"val_{run_id}.csv")
    dirs["freeze"].parent.mkdir(parents=True, exist_ok=True)
    tmp = dirs["freeze"].with_suffix(".json.tmp")
    tmp.write_text(json.dumps(freeze, indent=2, default=float))
    os.replace(tmp, dirs["freeze"])
    print(f"frozen {len(freeze['runs'])} runs -> {relative(dirs['freeze'])}")
    return freeze


# ---------------------------------------------------------------------------
# Step 2: final smartphone test inference (deliberate, once)
# ---------------------------------------------------------------------------
def validate_frozen_runs(freeze: dict) -> list[str]:
    problems = []
    if freeze.get("class_names") != CLASS_NAMES:
        problems.append("class mapping differs from the freeze")
    for run_id, info in freeze["runs"].items():
        ckpt = ROOT / info["checkpoint"]
        if not ckpt.exists():
            problems.append(f"{run_id}: checkpoint missing")
            continue
        if sha256_file(ckpt) != info["checkpoint_sha256"]:
            problems.append(f"{run_id}: checkpoint changed after the freeze")
        try:
            load_checkpoint(ckpt)
        except Exception as e:                                     # noqa: BLE001
            problems.append(f"{run_id}: checkpoint cannot be loaded ({type(e).__name__})")
        if not info["temperature"] > 0:
            problems.append(f"{run_id}: invalid temperature")
        if not 0.0 <= info["threshold"] <= 1.0:
            problems.append(f"{run_id}: invalid threshold")
    return problems


def run_test_inference(resume_missing: bool = False) -> None:
    dirs = output_dirs()
    if not dirs["freeze"].exists():
        raise SystemExit("run `python -m src.evaluate freeze` first")
    freeze = json.loads(dirs["freeze"].read_text())
    problems = validate_frozen_runs(freeze)
    try:
        validate_frozen_test_set()                                   # hashes, images, design
    except Exception as e:                                           # noqa: BLE001
        problems.append(str(e))
    manifest_path = ROOT / "data" / "test_public" / "test_manifest.csv"
    if freeze.get("test_manifest_sha256") != sha256_file(manifest_path):
        problems.append("test manifest differs from the one recorded at the evaluation freeze")
    existing = [r for r in freeze["runs"] if (dirs["pred"] / f"test_{r}.csv").exists()]
    if existing and not resume_missing:
        problems.append(f"test predictions already exist for {existing}; "
                        "use --resume-missing to run ONLY the missing runs")
    if problems:                                                     # nothing processed yet
        raise SystemExit("final evaluation refused:\n  - " + "\n  - ".join(problems))

    manifest = read_manifest(manifest_path)
    manifest["class_id"] = manifest.true_label.map(CLASS_NAMES.index)
    if "condition" not in manifest:
        manifest["condition"] = [condition_of(l, p) for l, p in zip(manifest.lighting, manifest.packaging)]
    device = get_device()
    for run_id, info in freeze["runs"].items():
        out = dirs["pred"] / f"test_{run_id}.csv"
        if out.exists():
            print(f"[keep] {relative(out)} (already completed, not recomputed)")
            continue
        model = build_model(info["model"], pretrained=False)          # weights come from checkpoint
        model.load_state_dict(load_checkpoint(ROOT / info["checkpoint"], device)["model_state_dict"])
        model.to(device)
        cfg = info["config"]
        loader = DataLoader(ImageDataset(manifest, build_eval_transform(cfg["data"]["image_size"])),
                            batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)
        logits, labels = predict_logits(model, loader, device)
        atomic_csv(build_prediction_frame(manifest.image_id, labels, logits, info["temperature"],
                                          info["threshold"], info["experiment_id"], info["model"],
                                          info["seed"], meta=manifest[["image_id"] + [c for c in META_COLUMNS + OPTIONAL_META
                                                                         if c in manifest]]), out)
        print("saved", relative(out))


# ---------------------------------------------------------------------------
# Step 3: report from saved predictions only
# ---------------------------------------------------------------------------
def load_and_check_predictions(freeze: dict, dirs: dict, split: str,
                               expected_ids: pd.DataFrame | None) -> tuple[dict, list[str]]:
    """Read {run_id: frame} for 'val' or 'test' and list every consistency problem."""
    files, problems = {}, []
    expected = set(freeze["runs"])
    found = {f.stem[len(split) + 1:]: f for f in dirs["pred"].glob(f"{split}_*.csv")}
    missing, unexpected = expected - set(found), set(found) - expected
    if missing:
        problems.append(f"{split}: missing prediction files for {sorted(missing)}")
    if unexpected:
        problems.append(f"{split}: unexpected prediction files {sorted(unexpected)}")
    for run_id in sorted(expected & set(found)):
        p = read_predictions(found[run_id])
        info = freeze["runs"][run_id]
        if int(p.seed.iloc[0]) != info["seed"] or p.experiment_id.iloc[0] != info["experiment_id"]:
            problems.append(f"{split}/{run_id}: seed or experiment differs from the freeze")
        if not np.allclose(p.temperature, info["temperature"]) or not np.allclose(p.threshold, info["threshold"]):
            problems.append(f"{split}/{run_id}: temperature/threshold differ from the freeze")
        if p.image_id.duplicated().any():
            problems.append(f"{split}/{run_id}: duplicate image ids")
        if (p.true_label != p.true_id.map(lambda i: CLASS_NAMES[i])).any():
            problems.append(f"{split}/{run_id}: true_label and true_id disagree")
        if expected_ids is not None:
            m = p[["image_id", "true_label"]].merge(expected_ids, on="image_id", how="outer",
                                                    suffixes=("", "_expected"), indicator=True)
            if len(p) != len(expected_ids) or (m._merge != "both").any():
                problems.append(f"{split}/{run_id}: image ids/row count differ from the manifest")
            elif (m.true_label != m.true_label_expected).any():
                problems.append(f"{split}/{run_id}: true labels differ from the manifest")
        files[run_id] = p
    ids = {tuple(sorted(p.image_id)) for p in files.values()}
    if len(ids) > 1:
        problems.append(f"{split}: runs contain different image sets")
    return files, problems


def metrics_table(files: dict, n_bins: int) -> pd.DataFrame:
    """One row per run: classification, calibration and selective metrics."""
    rows = []
    for run_id, p in files.items():
        logits, y = logits_of(p), p.true_id.to_numpy()
        cal_pred = p[[f"prob_cal_{n}" for n in CLASS_NAMES]].to_numpy().argmax(axis=1)
        m = classification_metrics(y, p.predicted_id)
        cal = calibration_summary(logits, y, float(p.temperature.iloc[0]), n_bins)
        sel = selective_metrics(p.calibrated_confidence, p.predicted_id == y, float(p.threshold.iloc[0]))
        rows.append({"run_id": run_id, "experiment_id": p.experiment_id.iloc[0],
                     "model": p.model.iloc[0], "seed": int(p.seed.iloc[0]), **m, **cal, **sel,
                     "calibration_changed_predictions": int((cal_pred != p.predicted_id).sum())})
    return pd.DataFrame(rows)


def by_experiment(files: dict) -> dict[str, dict[int, pd.DataFrame]]:
    out: dict = {}
    for p in files.values():
        # same row order (sorted by image_id) for every seed of an experiment
        out.setdefault(p.experiment_id.iloc[0], {})[int(p.seed.iloc[0])] = \
            p.sort_values("image_id").reset_index(drop=True)
    return out


def aligned_predictions(frames: dict[int, pd.DataFrame], order) -> dict[int, np.ndarray]:
    return {s: p.set_index("image_id").loc[order, "predicted_id"].to_numpy() for s, p in frames.items()}


def report(eval_cfg: dict, root: Path = ROOT, n_iter: int | None = None) -> dict:
    """All tables and figures from saved predictions. Returns {'problems': [...], ...}."""
    dirs = output_dirs(root)
    if not dirs["freeze"].exists():
        raise SystemExit("no evaluation freeze yet: nothing to report")
    freeze = json.loads(dirs["freeze"].read_text())
    n_bins, bs = eval_cfg["ece_bins"], eval_cfg["bootstrap"]
    n_iter = n_iter or bs["iterations"]
    tdir, fdir = dirs["tables"], dirs["figures"]
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    val_expected = load_split("val")[["image_id", "class_name"]].rename(columns={"class_name": "true_label"}) \
        if root == ROOT else None
    manifest_path = root / "data" / "test_public" / "test_manifest.csv"
    test_expected = read_manifest(manifest_path)[["image_id", "true_label"]] if manifest_path.exists() else None
    val, problems = load_and_check_predictions(freeze, dirs, "val", val_expected)
    test, test_problems = load_and_check_predictions(freeze, dirs, "test", test_expected)
    test_available = bool(test)
    problems += test_problems if test_available else []
    if problems:
        raise SystemExit("report refused, prediction files are inconsistent:\n  - " + "\n  - ".join(problems))

    summary = {}
    for split, files in [("validation", val), ("test", test)]:
        if not files:
            continue
        per_run = metrics_table(files, n_bins)
        per_run.to_csv(tdir / f"{split}_metrics_per_run.csv", index=False)
        mean_std_across_seeds(per_run, ["experiment_id", "model"]).to_csv(
            tdir / f"{split}_metrics_mean_std.csv", index=False)
        summary[split] = per_run
        for exp, frames in by_experiment(files).items():
            pooled = pd.concat(frames.values())
            y = pooled.true_id.to_numpy()
            cm = confusion_matrix(y, pooled.predicted_id)
            pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                tdir / f"{split}_confusion_{exp}.csv")
            plots.confusion_figure(cm, f"{split.capitalize()} {exp} (pooled over {len(frames)} seeds)",
                                   fdir / f"{split}_confusion_{exp}.png")
            raw = pooled[[f"prob_raw_{n}" for n in CLASS_NAMES]].to_numpy()
            cal = pooled[[f"prob_cal_{n}" for n in CLASS_NAMES]].to_numpy()
            plots.reliability_figure(raw, cal, y, f"{split.capitalize()} {exp}: reliability "
                                     f"(pooled over seeds)", fdir / f"{split}_reliability_{exp}.png", n_bins)
            pd.concat([pd.DataFrame(reliability_table(raw, y, n_bins)).assign(scaling="before"),
                       pd.DataFrame(reliability_table(cal, y, n_bins)).assign(scaling="after")]) \
                .to_csv(tdir / f"{split}_calibration_bins_{exp}.csv", index=False)
            correct = (pooled.predicted_id == pooled.true_id).to_numpy()
            plots.confidence_histogram(pooled.raw_confidence.to_numpy(), pooled.calibrated_confidence.to_numpy(),
                                       correct, f"{split.capitalize()} {exp}: confidence distribution",
                                       fdir / f"{split}_confidence_{exp}.png")
        curves, thresholds, rows = {}, {}, []
        for run_id, p in files.items():
            c = pd.DataFrame(coverage_accuracy_curve(p.calibrated_confidence, p.predicted_id == p.true_id))
            label = f"{p.experiment_id.iloc[0]} s{int(p.seed.iloc[0])}"
            curves[label], thresholds[label] = c, float(p.threshold.iloc[0])
            rows.append(c.assign(run_id=run_id))
        pd.concat(rows).to_csv(tdir / f"{split}_coverage_accuracy_curves.csv", index=False)
        plots.selective_figure(curves, thresholds, f"{split.capitalize()} selective prediction",
                               fdir / f"{split}_selective.png")

    training_curve_figures(freeze, fdir)
    if not test_available:
        print("no smartphone test predictions yet: validation report only")
        return {"problems": [], "test_available": False}

    # ----- validation vs test and bootstrap -----
    val_ms = mean_std_across_seeds(summary["validation"], ["experiment_id", "model"])
    test_ms = mean_std_across_seeds(summary["test"], ["experiment_id", "model"])
    comp = val_ms[["experiment_id", "macro_f1_mean", "accuracy_mean"]].merge(
        test_ms[["experiment_id", "macro_f1_mean", "accuracy_mean"]], on="experiment_id",
        suffixes=("_validation", "_test"))
    comp["domain_drop_macro_f1_pp"] = 100 * (comp.macro_f1_mean_validation - comp.macro_f1_mean_test)
    comp.to_csv(tdir / "validation_vs_test.csv", index=False)

    a_id, b_id = eval_cfg["primary_comparison"]
    t_exp, v_exp = by_experiment(test), by_experiment(val)
    first_test = next(iter(test.values()))
    order, y_test = first_test.image_id.to_numpy(), first_test.true_id.to_numpy()
    first_val = next(iter(val.values()))
    v_order, y_val = first_val.image_id.to_numpy(), first_val.true_id.to_numpy()
    results = [{"analysis": f"paired test macro-F1 difference {b_id} - {a_id}",
                **paired_bootstrap_difference(y_test, aligned_predictions(t_exp[a_id], order),
                                              aligned_predictions(t_exp[b_id], order),
                                              n_iter, bs["seed"], bs["ci_level"])}]
    if object_grouping_valid(first_test):          # only with a real physical-object grouping
        objects = first_test.set_index("image_id").loc[order, "object_id"].to_numpy()
        results.append({"analysis": f"cluster (object_id) test difference {b_id} - {a_id}",
                        **cluster_bootstrap_difference(y_test, aligned_predictions(t_exp[a_id], order),
                                                       aligned_predictions(t_exp[b_id], order), objects,
                                                       n_iter, bs["seed"], bs["ci_level"])})
    else:
        results.append({"analysis": f"cluster (object_id) test difference {b_id} - {a_id}",
                        "note": "not performed: physical object identity unknown for some photographs"})
    for exp in sorted(t_exp):
        results.append({"analysis": f"domain drop (validation - test) {exp}",
                        **domain_drop_bootstrap(y_val, aligned_predictions(v_exp[exp], v_order), y_test,
                                                aligned_predictions(t_exp[exp], order),
                                                n_iter, bs["seed"], bs["ci_level"])})
    table = pd.DataFrame(results)
    for col in ["observed", "ci_low", "ci_high", "bootstrap_mean"]:
        table[f"{col}_pp"] = 100 * table[col]
    if "per_seed_observed" in table:
        table["per_seed_observed_pp"] = table.per_seed_observed.apply(
            lambda d: json.dumps({str(k): round(100 * v, 2) for k, v in d.items()}) if isinstance(d, dict) else "")
        table = table.drop(columns=["per_seed_observed"])
    table.to_csv(tdir / "bootstrap_results.csv", index=False)

    condition_analysis(test, tdir, fdir, n_iter, bs)
    metadata_breakdown(test, tdir, fdir)
    business_simulation(test, tdir, root)
    gallery = failure_gallery(test, dirs["gallery"], root)
    return {"problems": [], "test_available": True, "n_unique_errors": gallery}


METADATA_GROUPS = {"lighting": ["normal", "low", "unknown"],
                   "packaging": ["none", "transparent", "other", "unknown"],
                   "composition": ["single_instance", "multiple_same_class"]}


def metadata_breakdown(test: dict, tdir: Path, fdir: Path) -> pd.DataFrame:
    """Descriptive metrics by lighting, packaging and composition (each with its own n).

    Not a causal comparison: these groups also differ in object, background and angle.
    """
    rows = []
    for run_id, p in test.items():
        for col in METADATA_GROUPS:
            if col not in p:
                continue
            for value, g in p.groupby(col):
                m = classification_metrics(g.true_id, g.predicted_id)
                rows.append({"run_id": run_id, "experiment_id": p.experiment_id.iloc[0],
                             "seed": int(p.seed.iloc[0]), "column": col, "group": value,
                             "n_images": len(g), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                             "manual_review_rate": 1 - g.accepted.astype(bool).mean()})
    per_run = pd.DataFrame(rows)
    if per_run.empty:
        return per_run
    per_run.to_csv(tdir / "test_metadata_breakdown_per_run.csv", index=False)
    agg = per_run.groupby(["experiment_id", "column", "group"])[
        ["n_images", "accuracy", "macro_f1", "manual_review_rate"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(tdir / "test_metadata_breakdown_mean_std.csv", index=False)
    for col, order in METADATA_GROUPS.items():
        sub = agg[agg.column == col]
        if len(sub):
            plots.group_figure(sub, col, order, "accuracy", fdir / f"test_by_{col}_accuracy.png")
    return agg


def condition_analysis(test: dict, tdir: Path, fdir: Path, n_iter: int, bs: dict) -> None:
    rows = []
    for run_id, p in test.items():
        for cond, g in p.groupby("condition"):
            m = classification_metrics(g.true_id, g.predicted_id)
            rows.append({"run_id": run_id, "experiment_id": p.experiment_id.iloc[0],
                         "seed": int(p.seed.iloc[0]), "condition": cond, "n_images": len(g),
                         "n_objects": g.object_id.nunique(), "accuracy": m["accuracy"],
                         "macro_f1": m["macro_f1"], "misclassification_rate": 1 - m["accuracy"],
                         "mean_calibrated_confidence": g.calibrated_confidence.mean(),
                         "manual_review_rate": 1 - g.accepted.astype(bool).mean()})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(tdir / "test_conditions_per_run.csv", index=False)
    numeric = ["n_images", "n_objects", "accuracy", "macro_f1", "misclassification_rate",
               "mean_calibrated_confidence", "manual_review_rate"]
    agg = per_run.groupby(["experiment_id", "condition"])[numeric].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(tdir / "test_conditions_mean_std.csv", index=False)
    plots.condition_figure(agg, "macro_f1", fdir / "test_conditions_macro_f1.png")
    plots.condition_figure(agg, "accuracy", fdir / "test_conditions_accuracy.png")
    plots.condition_figure(agg, "manual_review_rate", fdir / "test_conditions_manual_review.png")
    effects = []
    first = next(iter(test.values()))
    matched = matched_series_mask(first).to_numpy()   # paired comparisons ONLY on genuine matched series
    if matched.sum() == 0:
        pd.DataFrame([{"effect": "all", "note": "not performed: no complete matched A-D series; "
                       "see the descriptive per-condition table (confounded with object, background)"}]
                     ).to_csv(tdir / "test_condition_effects_object_bootstrap.csv", index=False)
        return
    for exp, frames in by_experiment(test).items():
        frames = {s: f[matched].reset_index(drop=True) for s, f in frames.items()}
        for cond, name in [("B", "transparent packaging (B - A)"), ("C", "low lighting (C - A)"),
                           ("D", "low lighting + packaging (D - A)")]:
            r = condition_difference_bootstrap(frames, cond, "A", n_iter, bs["seed"], bs["ci_level"])
            effects.append({"experiment_id": exp, "effect": name,
                            **{k: v for k, v in r.items()},
                            "observed_pp": 100 * r["observed"], "ci_low_pp": 100 * r["ci_low"],
                            "ci_high_pp": 100 * r["ci_high"]})
    pd.DataFrame(effects).to_csv(tdir / "test_condition_effects_object_bootstrap.csv", index=False)


def business_simulation(test: dict, tdir: Path, root: Path) -> None:
    prices = load_prices(str(root / "configs" / "prices.yaml")) if (root / "configs" / "prices.yaml").exists() \
        else load_prices()
    per_run = []
    for p in test.values():
        sim = simulate_transactions(build_scenarios(p), prices)
        per_run.append(summarize(sim, ["experiment_id", "model", "seed"]))
    per_run = pd.concat(per_run, ignore_index=True)
    per_run.to_csv(tdir / "business_SIMULATED_per_run.csv", index=False)
    summarize_over_seeds(per_run).to_csv(tdir / "business_SIMULATED_mean_std.csv", index=False)


def suggested_category(r) -> str:
    """A HYPOTHESIS from metadata only; the author confirms or corrects it manually."""
    if frozenset((r.true_label, r.predicted_label)) in SIMILAR_PAIRS:
        return "similar appearance"
    if r.lighting == "low" and r.packaging == "transparent":
        return "low lighting + packaging"
    if r.lighting == "low":
        return "low lighting"
    if r.packaging == "transparent":
        return "transparent packaging"
    return "other / uncertain"


def failure_gallery(test: dict, out_dir: Path, root: Path, min_errors: int = 12) -> int:
    """Unique misclassified PHOTOS (not repeated seeds), with the runs that got them wrong.

    The displayed run for a photo is the most confident wrong prediction. Primary
    experiments are not preferred silently: the 'runs_wrong' column lists every run.
    """
    errors = pd.concat([p[p.predicted_id != p.true_id] for p in test.values()], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {rid: int((p.predicted_id != p.true_id).sum()) for rid, p in test.items()}
    pd.Series(counts, name="n_errors").to_csv(out_dir / "errors_per_run.csv")
    if errors.empty:
        (out_dir / "README.txt").write_text("No misclassified test photographs in any run.\n")
        return 0
    errors["run"] = errors.experiment_id + "_seed" + errors.seed.astype(str)
    runs_wrong = errors.groupby("image_id").run.apply(lambda s: ";".join(sorted(s)))
    unique = (errors.sort_values("calibrated_confidence", ascending=False)
              .drop_duplicates("image_id").set_index("image_id"))
    unique["runs_wrong"] = runs_wrong
    unique = unique.reset_index()
    unique["suggested_category"] = [suggested_category(r) for r in unique.itertuples()]
    manifest = read_manifest(root / "data" / "test_public" / "test_manifest.csv")
    unique = unique.merge(manifest[["image_id", "file_path"]], on="image_id", how="left")
    unique["image_path"] = [str(root / f) for f in unique.file_path]
    cols = ["image_id", "true_label", "predicted_label", "calibrated_confidence", "model", "seed",
            "runs_wrong", "lighting", "packaging", "background", "angle", "suggested_category"]
    unique[cols].to_csv(out_dir / "unique_errors.csv", index=False)
    unique[["image_id", "true_label", "predicted_label", "runs_wrong", "suggested_category"]] \
        .assign(human_category="", human_notes="") \
        .to_csv(out_dir / "error_interpretation_template.csv", index=False)
    n = len(unique)
    note = (f"{n} unique misclassified photographs across {len(test)} runs "
            f"({'meets' if n >= min_errors else 'BELOW'} the required {min_errors}). "
            "Categories are suggestions from metadata, to be confirmed by the author.\n")
    (out_dir / "README.txt").write_text(note)
    for cat, g in unique.groupby("suggested_category"):
        plots.error_gallery(g.head(24), f"Genuine test errors: {cat} ({len(g)} photos)",
                            out_dir / f"gallery_{cat.replace(' / ', '_').replace(' + ', '_').replace(' ', '_')}.png")
    plots.error_gallery(unique.head(24), f"Genuine test errors ({n} unique photos)",
                        out_dir / "gallery_all.png")
    print(note.strip())
    return n


def training_curve_figures(freeze: dict, fdir: Path) -> None:
    histories: dict = {}
    for run_id, info in freeze["runs"].items():
        h = train_module.RUNS_DIR / run_id / "history.csv"
        if h.exists():
            histories.setdefault(info["experiment_id"], {})[info["seed"]] = pd.read_csv(h)
    for exp, h in histories.items():
        plots.training_curves(h, f"Training curves {exp}", fdir / f"training_curves_{exp}.png")


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluation: freeze -> test -> report")
    ap.add_argument("step", choices=["freeze", "test", "report"])
    ap.add_argument("--i-confirm-final-evaluation", action="store_true",
                    help="required for the one-time smartphone test inference")
    ap.add_argument("--resume-missing", action="store_true",
                    help="continue an interrupted final evaluation: only runs without predictions")
    args = ap.parse_args()
    eval_cfg = load_yaml(EVAL_CONFIG)
    if args.step == "freeze":
        freeze_evaluation(eval_cfg)
    elif args.step == "test":
        if not args.i_confirm_final_evaluation:
            raise SystemExit("final test evaluation needs --i-confirm-final-evaluation")
        run_test_inference(resume_missing=args.resume_missing)
    else:
        report(eval_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Selective prediction: accept a prediction only if its confidence >= threshold.

coverage           = accepted / all
selective accuracy = correct among accepted / accepted
abstention rate    = 1 - coverage  (these cases go to MANUAL_REVIEW)

The threshold is chosen on VALIDATION data only and then frozen.
"""
from __future__ import annotations

import numpy as np


def selective_metrics(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> dict:
    """Coverage, selective accuracy and abstention for one threshold."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    accepted = confidence >= threshold
    n_acc = int(accepted.sum())
    return {"threshold": float(threshold),
            "n_total": int(len(confidence)),
            "n_accepted": n_acc,
            "n_rejected": int(len(confidence)) - n_acc,
            "coverage": n_acc / len(confidence) if len(confidence) else np.nan,
            "abstention_rate": 1 - n_acc / len(confidence) if len(confidence) else np.nan,
            # undefined (NaN) when nothing is accepted
            "selective_accuracy": float(correct[accepted].mean()) if n_acc else np.nan}


def coverage_accuracy_curve(confidence, correct, thresholds=None) -> list[dict]:
    """selective_metrics for a grid of thresholds (default 0.00, 0.01, ..., 1.00)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    return [selective_metrics(confidence, correct, t) for t in thresholds]


def select_threshold(val_confidence, val_correct, min_selective_accuracy: float = 0.90,
                     min_accepted: int = 30, grid_step: float = 0.01,
                     fallback_threshold: float = 0.80) -> dict:
    """Rule fixed before testing (validation data only):

    among thresholds 0.00, 0.01, ..., 0.99 keep those with selective accuracy
    >= min_selective_accuracy AND at least min_accepted accepted validation images;
    choose the one with the highest coverage (ties -> the lower threshold).
    If none qualifies, report target_achieved = False and use fallback_threshold.
    """
    grid = np.round(np.arange(0.0, 1.0, grid_step), 6)
    candidates = [m for m in coverage_accuracy_curve(val_confidence, val_correct, grid)
                  if m["n_accepted"] >= min_accepted
                  and m["selective_accuracy"] >= min_selective_accuracy]
    if candidates:
        best = max(candidates, key=lambda m: (m["coverage"], -m["threshold"]))
        return {**best, "target_achieved": True, "rule": _rule_text(min_selective_accuracy, min_accepted)}
    fallback = selective_metrics(val_confidence, val_correct, fallback_threshold)
    return {**fallback, "target_achieved": False,
            "rule": _rule_text(min_selective_accuracy, min_accepted) + f"; fallback {fallback_threshold}"}


def _rule_text(acc: float, n: int) -> str:
    return f"max validation coverage s.t. selective accuracy >= {acc} and accepted >= {n}"

"""SIMULATED self-checkout verification and hypothetical financial loss.

Scenario: the customer selects a product on the screen and puts the item on the
scale; the camera model predicts the product with a CALIBRATED confidence
(temperature fitted on validation, threshold chosen on validation, both frozen
per model and seed).

Decision rule (in this priority order):
  1. confidence missing/NaN/inf, or < threshold  -> MANUAL_REVIEW   (uncertainty)
  2. predicted == customer-selected               -> APPROVED
  3. predicted != customer-selected               -> PRODUCT_MISMATCH (a staff member checks)

The system never accuses a customer and never changes a price automatically; it only
approves or asks a staff member to check. All money values are SIMULATED
(configs/prices.yaml contains placeholder prices).

Money quantities:
  potential_price_difference  model-based: price(predicted) - price(selected), for
                              PRODUCT_MISMATCH only (what the system believes).
  true_price_difference       ground truth: price(true) - price(selected).
  simulated_underpayment      loss that actually happens: the customer selected a
                              cheaper wrong product AND the system approved it.
  simulated_prevented_loss    the same amount when the transaction was flagged.
                              ASSUMPTION: a manual review always finds the true
                              product, so every flagged underpayment is prevented.
  Baseline "no verification": every transaction is approved, so the baseline loss is
  the total underpayment of all substitution transactions.
"""
from __future__ import annotations

import math

import pandas as pd

from src.utils import CLASS_NAMES, load_yaml

APPROVED, MISMATCH, REVIEW = "APPROVED", "PRODUCT_MISMATCH", "MANUAL_REVIEW"


def load_prices(path: str = "configs/prices.yaml") -> dict:
    cfg = load_yaml(path)
    missing = set(CLASS_NAMES) - set(cfg.get("price_per_kg", {}))
    if missing:
        raise ValueError(f"prices missing for {sorted(missing)}")
    if any((not isinstance(v, (int, float))) or v <= 0 for v in cfg["price_per_kg"].values()):
        raise ValueError("every price per kg must be a positive number")
    return cfg


def _check_product(name: str, role: str) -> None:
    if name not in CLASS_NAMES:
        raise ValueError(f"invalid {role} product '{name}'; allowed: {CLASS_NAMES}")


def verify(selected: str, predicted: str, confidence: float, threshold: float) -> str:
    """APPROVED / PRODUCT_MISMATCH / MANUAL_REVIEW for one transaction.

    A confidence equal to the threshold is accepted (confidence >= threshold).
    Invalid confidence values (None, NaN, inf, outside [0, 1]) never approve: MANUAL_REVIEW.
    """
    _check_product(selected, "selected")
    _check_product(predicted, "predicted")
    try:
        c = float(confidence)
    except (TypeError, ValueError):
        return REVIEW
    if not math.isfinite(c) or not 0.0 <= c <= 1.0 or c < threshold:
        return REVIEW
    return APPROVED if predicted == selected else MISMATCH


def price_difference(selected: str, other: str, weight_kg: float, price_per_kg: dict) -> float:
    """(price of `other` - price of `selected`) * weight. Positive = the customer would underpay."""
    _check_product(selected, "selected")
    _check_product(other, "other")
    if not isinstance(weight_kg, (int, float)) or not math.isfinite(weight_kg) or weight_kg <= 0:
        raise ValueError(f"weight must be a positive number of kilograms, got {weight_kg!r}")
    return (price_per_kg[other] - price_per_kg[selected]) * weight_kg


def simulate_transactions(df: pd.DataFrame, prices: dict,
                          confidence_col: str = "calibrated_confidence") -> pd.DataFrame:
    """Apply the decision rule to many transactions (one row = one simulated purchase).

    df columns: true_label, selected_label, predicted_label, threshold, <confidence_col>,
    optional weight_kg. The threshold column holds the frozen threshold of the model/seed
    that produced the prediction.
    """
    for col in ["true_label", "selected_label", "predicted_label", "threshold", confidence_col]:
        if col not in df.columns:
            raise ValueError(f"missing column '{col}'")
    ppk = prices["price_per_kg"]
    out = df.copy()
    if "weight_kg" not in out:
        out["weight_kg"] = float(prices.get("default_weight_kg", 1.0))
    out["decision"] = [verify(s, p, c, t) for s, p, c, t in
                       zip(out.selected_label, out.predicted_label, out[confidence_col], out.threshold)]
    out["potential_price_difference"] = [
        price_difference(s, p, w, ppk) if d == MISMATCH else 0.0
        for s, p, w, d in zip(out.selected_label, out.predicted_label, out.weight_kg, out.decision)]
    out["true_price_difference"] = [price_difference(s, t, w, ppk) for s, t, w in
                                    zip(out.selected_label, out.true_label, out.weight_kg)]
    underpay = out.true_price_difference.clip(lower=0)          # only underpayment is a loss
    out["simulated_underpayment"] = underpay.where(out.decision == APPROVED, 0.0)
    out["simulated_prevented_loss"] = underpay.where(out.decision != APPROVED, 0.0)
    out["baseline_underpayment_no_verification"] = underpay     # everything approved
    out["honest_customer"] = out.selected_label == out.true_label
    out["false_alarm"] = out.honest_customer & (out.decision != APPROVED)
    out["simulated"] = True
    return out


def build_scenarios(pred: pd.DataFrame) -> pd.DataFrame:
    """Simulated purchases from a prediction file (src/evaluate.build_prediction_frame).

    For every photo and run: one honest purchase (selected = true product) and one
    hypothetical substitution per other product (selected = each other class).
    """
    keep = [c for c in ["image_id", "experiment_id", "model", "seed", "true_label",
                        "predicted_label", "calibrated_confidence", "threshold",
                        "lighting", "packaging", "weight_kg"] if c in pred.columns]
    rows = []
    for r in pred[keep].to_dict("records"):
        for selected in CLASS_NAMES:
            rows.append({**r, "selected_label": selected,
                         "scenario": "honest" if selected == r["true_label"] else "substitution"})
    return pd.DataFrame(rows)


def summarize(sim: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Rates and SIMULATED money per scenario (and optionally per experiment/seed).

    Summaries are computed per run; different seeds are NOT added together as if they
    were separate purchases (average the per-seed rows instead, see summarize_over_seeds).
    """
    keys = (by or []) + ["scenario"]
    g = sim.groupby(keys)
    n = g.size()
    out = pd.DataFrame({
        "transactions": n,
        "approval_rate": g.decision.apply(lambda d: (d == APPROVED).mean()),
        "product_mismatch_rate": g.decision.apply(lambda d: (d == MISMATCH).mean()),
        "manual_review_rate": g.decision.apply(lambda d: (d == REVIEW).mean()),
        "false_alarm_rate": g.apply(lambda x: x.false_alarm.sum() / max(1, x.honest_customer.sum()),
                                    include_groups=False),
        "potential_price_difference_SIMULATED": g.potential_price_difference.sum(),
        "underpayment_with_verification_SIMULATED": g.simulated_underpayment.sum(),
        "prevented_loss_SIMULATED": g.simulated_prevented_loss.sum(),
        "underpayment_without_verification_SIMULATED": g.baseline_underpayment_no_verification.sum(),
    })
    return out.reset_index()


def summarize_over_seeds(per_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds of the per-run summaries (one experiment = one row per scenario)."""
    numeric = [c for c in per_run.columns if c not in ("experiment_id", "model", "seed", "scenario")]
    agg = per_run.groupby(["experiment_id", "scenario"])[numeric].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = per_run.groupby(["experiment_id", "scenario"]).seed.nunique()
    return agg.reset_index()

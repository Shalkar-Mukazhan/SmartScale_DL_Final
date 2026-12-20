"""Confidence calibration: softmax, NLL, ECE, reliability diagram, temperature scaling.

A model is *calibrated* if, among all predictions made with confidence ~0.8,
about 80 % are correct. Temperature scaling divides all logits by one positive
number T (fitted on validation logits only):  p = softmax(z / T).
T > 1 makes the model less confident, T < 1 more confident; the predicted class
(argmax) never changes, so accuracy and F1 stay identical.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of logits / T (numerically stable: subtract the row maximum)."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """Negative log-likelihood = mean of -log p(true class). Lower is better."""
    p_true = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(p_true, eps, 1.0))))


def reliability_table(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per confidence bin: number of samples, mean confidence, accuracy.

    Bins are equal-width: (0, 0.1], (0.1, 0.2], ..., (0.9, 1.0]. Empty bins are kept
    in the table with count 0 (and NaN accuracy/confidence) but contribute 0 to ECE.
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        n = int(in_bin.sum())
        rows.append({"bin_lower": lo, "bin_upper": hi, "count": n,
                     "mean_confidence": float(confidence[in_bin].mean()) if n else np.nan,
                     "accuracy": float(correct[in_bin].mean()) if n else np.nan})
    return rows


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """ECE = sum over bins of (n_bin / N) * |accuracy_bin - confidence_bin|."""
    n_total = len(labels)
    return float(sum(r["count"] / n_total * abs(r["accuracy"] - r["mean_confidence"])
                     for r in reliability_table(probs, labels, n_bins) if r["count"] > 0))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray,
                    bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Find T > 0 minimising validation NLL of softmax(logits / T).

    We search over log(T), which guarantees T > 0. Use VALIDATION logits only.
    """
    def objective(log_t: float) -> float:
        return nll(softmax(val_logits, np.exp(log_t)), val_labels)

    result = minimize_scalar(objective, bounds=(np.log(bounds[0]), np.log(bounds[1])),
                             method="bounded", options={"xatol": 1e-6})
    return float(np.exp(result.x))


def calibration_summary(logits: np.ndarray, labels: np.ndarray, temperature: float,
                        n_bins: int = 10) -> dict:
    """NLL and ECE before (T = 1) and after temperature scaling."""
    raw, cal = softmax(logits), softmax(logits, temperature)
    return {"temperature": temperature,
            "nll_before": nll(raw, labels), "nll_after": nll(cal, labels),
            "ece_before": expected_calibration_error(raw, labels, n_bins),
            "ece_after": expected_calibration_error(cal, labels, n_bins)}


def plot_reliability_diagram(ax, probs: np.ndarray, labels: np.ndarray, title: str,
                             n_bins: int = 10, color: str = "#257de0") -> None:
    """Bars = accuracy per confidence bin; dashed diagonal = perfect calibration."""
    table = reliability_table(probs, labels, n_bins)
    centers = [(r["bin_lower"] + r["bin_upper"]) / 2 for r in table]
    accuracy = [0 if r["count"] == 0 else r["accuracy"] for r in table]
    ax.bar(centers, accuracy, width=1 / n_bins * 0.9, color=color, label="accuracy")
    ax.plot([0, 1], [0, 1], "--", color="#666666", label="perfect calibration")
    ece = expected_calibration_error(probs, labels, n_bins)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy",
           title=f"{title} (ECE = {ece:.3f})")
    ax.legend(frameon=False, loc="upper left")

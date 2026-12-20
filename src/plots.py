"""Report figures (all from saved predictions / histories; no model inference).

Every figure: white background, English labels, 300 DPI PNG, consistent colours.
The numbers behind each figure are saved as CSV by src/evaluate.py.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")                                   # files only, no window
import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
from matplotlib.ticker import MaxNLocator               # noqa: E402
from PIL import Image                                   # noqa: E402

from src.calibration import plot_reliability_diagram    # noqa: E402
from src.utils import CLASS_NAMES                       # noqa: E402

EXPERIMENT_COLORS = {"E1": "#257de0", "E2": "#f47230", "E3": "#00b894"}
SEED_STYLES = ["-", "--", ":"]
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def confusion_figure(cm: np.ndarray, title: str, path) -> None:
    """Absolute counts (left) and row-normalised recall per true class (right)."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, data, fmt, sub in [(axes[0], cm, "{:.0f}", "counts"),
                               (axes[1], norm, "{:.2f}", "row-normalised")]:
        ax.imshow(data, cmap="Blues", vmin=0)
        ax.grid(False)
        ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{title} ({sub})")
        top = data.max() if data.max() > 0 else 1
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if data[i, j] > top / 2 else "#191919")
    save(fig, path)


def reliability_figure(probs_raw, probs_cal, labels, title: str, path, n_bins: int = 10) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    plot_reliability_diagram(axes[0], probs_raw, labels, "Before temperature scaling", n_bins)
    plot_reliability_diagram(axes[1], probs_cal, labels, "After temperature scaling", n_bins,
                             color="#00b894")
    fig.suptitle(title, fontweight="bold")
    save(fig, path)


def confidence_histogram(conf_raw, conf_cal, correct, title: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, conf, name in [(axes[0], conf_raw, "raw"), (axes[1], conf_cal, "calibrated")]:
        ax.hist(conf[correct], bins=bins, color="#00b894", alpha=0.8, label="correct")
        ax.hist(conf[~correct], bins=bins, color="#ec4647", alpha=0.8, label="wrong")
        ax.set_xlabel(f"{name.capitalize()} confidence")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Number of images")
    fig.suptitle(title, fontweight="bold")
    save(fig, path)


def selective_figure(curves: dict, thresholds: dict, title: str, path) -> None:
    """curves: {label: DataFrame(threshold, coverage, selective_accuracy)};
    thresholds: {label: frozen threshold} (highlighted)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    seen: dict[str, int] = {}                       # colour = experiment, line style = seed
    for label, c in sorted(curves.items()):
        exp = label.split()[0]
        color = EXPERIMENT_COLORS.get(exp, "#666666")
        style = SEED_STYLES[seen.get(exp, 0) % 3]
        seen[exp] = seen.get(exp, 0) + 1
        axes[0].plot(c.coverage, c.selective_accuracy, style, color=color, label=label)
        axes[1].plot(c.threshold, c.coverage, style, color=color, label=label)
        axes[2].plot(c.threshold, c.selective_accuracy, style, color=color, label=label)
        t = thresholds.get(label)
        if t is not None:
            row = c.iloc[(c.threshold - t).abs().argmin()]
            axes[0].plot(row.coverage, row.selective_accuracy, "o", color=color, markersize=7)
            axes[1].axvline(t, color=color, linewidth=0.8, linestyle="--")
            axes[2].axvline(t, color=color, linewidth=0.8, linestyle="--")
    axes[0].set(xlabel="Coverage", ylabel="Selective accuracy", title="Coverage vs accuracy",
                xlim=(0, 1.02))
    axes[1].set(xlabel="Confidence threshold", ylabel="Coverage", title="Threshold vs coverage")
    axes[2].set(xlabel="Confidence threshold", ylabel="Selective accuracy",
                title="Threshold vs selective accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title} (dots / dashed lines = validation-selected threshold)", fontweight="bold")
    save(fig, path)


def group_figure(table: pd.DataFrame, column: str, order: list[str], metric: str, path) -> None:
    """Grouped bars for one metadata column (e.g. lighting), one bar per experiment, with n."""
    exps = sorted(table.experiment_id.unique())
    order = [g for g in order if g in set(table.group)]
    if not order:
        return
    x = np.arange(len(order))
    width = 0.8 / max(1, len(exps))
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, e in enumerate(exps):
        d = table[table.experiment_id == e].set_index("group").reindex(order)
        ax.bar(x + (k - (len(exps) - 1) / 2) * width, d[f"{metric}_mean"], width,
               yerr=d[f"{metric}_std"].fillna(0), capsize=3,
               color=EXPERIMENT_COLORS.get(e, "#666666"), label=e)
    n = table.groupby("group").n_images_mean.first().reindex(order)
    ax.set_xticks(x, [f"{g}\n(n={int(v)})" for g, v in zip(order, n)])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(f"{metric.replace('_', ' ')} (mean ± SD over seeds)")
    ax.set_title(f"Smartphone test: {metric.replace('_', ' ')} by {column} (descriptive)")
    ax.legend(frameon=False, ncol=len(exps))
    save(fig, path)


def condition_figure(table: pd.DataFrame, metric: str, path) -> None:
    """Grouped bars: conditions A-D on the x-axis, one bar per experiment (mean over seeds)."""
    exps = sorted(table.experiment_id.unique())
    conds = ["A", "B", "C", "D"]
    labels = ["A normal\nno bag", "B normal\nbag", "C low\nno bag", "D low\nbag"]
    x = np.arange(len(conds))
    width = 0.8 / max(1, len(exps))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, e in enumerate(exps):
        d = table[table.experiment_id == e].set_index("condition").reindex(conds)
        bars = ax.bar(x + (k - (len(exps) - 1) / 2) * width, d[f"{metric}_mean"], width,
                      yerr=d[f"{metric}_std"].fillna(0), capsize=3,
                      color=EXPERIMENT_COLORS.get(e, "#666666"), label=e)
        for b, sd in zip(bars, d[f"{metric}_std"].fillna(0)):
            # label above the error bar so the two never overlap
            ax.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height() + sd),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(f"{metric.replace('_', ' ')} (mean ± SD over seeds)")
    ax.set_title(f"Smartphone test: {metric.replace('_', ' ')} by capture condition")
    ax.legend(frameon=False, ncol=len(exps))
    save(fig, path)


def training_curves(histories: dict, title: str, path) -> None:
    """histories: {seed: history DataFrame}. Marks best epoch (*) and early stop (x)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for k, (seed, h) in enumerate(sorted(histories.items())):
        style = SEED_STYLES[k % 3]
        axes[0].plot(h.epoch, h.train_loss, style, color="#257de0", label=f"train, seed {seed}")
        axes[0].plot(h.epoch, h.val_loss, style, color="#f47230", label=f"val, seed {seed}")
        axes[1].plot(h.epoch, h.train_accuracy, style, color="#257de0", label=f"train, seed {seed}")
        axes[1].plot(h.epoch, h.val_accuracy, style, color="#f47230", label=f"val, seed {seed}")
        axes[2].plot(h.epoch, h.val_macro_f1, style, color="#00b894", label=f"seed {seed}")
        best = h.loc[h.val_macro_f1.idxmax()]
        axes[2].plot(best.epoch, best.val_macro_f1, "*", color="#191919", markersize=11)
        last = h.iloc[-1]
        axes[2].plot(last.epoch, last.val_macro_f1, "x", color="#ec4647", markersize=8)
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Loss (val unweighted)")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    axes[2].set(xlabel="Epoch", ylabel="Validation macro-F1",
                title="Validation macro-F1 (* best, x last epoch)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))     # epochs are whole numbers
    fig.suptitle(title, fontweight="bold")
    save(fig, path)


def error_gallery(errors: pd.DataFrame, title: str, path, ncols: int = 4) -> None:
    """Real misclassified photos: true -> predicted, confidence, run, suggested category."""
    nrows = int(np.ceil(len(errors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), errors.itertuples()):
        img = Image.open(r.image_path).convert("RGB")      # image_path set by the caller
        img.thumbnail((500, 500))
        ax.imshow(img)
        ax.set_title(f"{r.image_id}\ntrue {r.true_label} -> pred {r.predicted_label} "
                     f"({r.calibrated_confidence:.2f})\n{r.model} seed {r.seed}\n"
                     f"suggested: {r.suggested_category}", fontsize=7, fontweight="normal")
    fig.suptitle(title, fontweight="bold")
    save(fig, path)

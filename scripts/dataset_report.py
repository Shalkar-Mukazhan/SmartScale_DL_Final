"""Phase 4 report: tables, class weights, academic figures and review galleries.

Reads only files produced by earlier steps (candidates, technical QC, quality_review,
review_history, excluded, dataset_manifest). Writes:
  results/tables/   class_distribution.csv, class_weights.csv, phase4_summary.csv,
                    funnel.csv, visual_rejection_reasons.csv, label_noise_summary.csv,
                    accept_changes_phase4.csv, technical_rejections.csv
  results/figures/phase4/            charts (English, static PNG)
  results/figures/final_review/<cls>/  contact sheets of ALL selected images (local only)
  results/figures/label_noise_examples/ wrong-label gallery + accepted vs rejected (local only)

Class weights are computed from the TRAIN split only:
    weight_c = N_train / (K * N_train_c)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, load_config, p  # noqa: E402
from review_history import load_history  # noqa: E402
from sheets import render_grid  # noqa: E402

# validated default categorical slots 1-5 (dataviz reference palette, light surface)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_labels(ax, bars, fmt="{:.0f}") -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)


def save(fig, cfg, name: str) -> None:
    out = p(cfg, "figures") / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def tables(cfg) -> dict[str, pd.DataFrame]:
    classes = cfg["classes"]
    sp, tb = p(cfg, "splits"), p(cfg, "tables")
    qr = pd.read_csv(sp / "quality_review.csv")
    m = pd.read_csv(sp / "dataset_manifest.csv")
    ex = pd.read_csv(sp / "excluded.csv").fillna("")
    out = {}

    # Step 10: distribution and weights (train only for weights)
    tr = m[m.split == "train"].class_name.value_counts().reindex(classes)
    va = m[m.split == "val"].class_name.value_counts().reindex(classes)
    K, N = len(classes), int(tr.sum())
    dist = pd.DataFrame({"class_id": range(K), "train": tr.values,
                         "train_pct": (100 * tr / N).round(2).values, "val": va.values,
                         "val_pct": (100 * va / va.sum()).round(2).values,
                         "total": (tr + va).values}, index=pd.Index(classes, name="class_name"))
    dist["train_ratio_to_smallest"] = (dist.train / dist.train.min()).round(3)
    dist.to_csv(tb / "class_distribution.csv")
    w = pd.DataFrame({"class_id": range(K), "n_train": tr.values,
                      "weight": (N / (K * tr)).round(4).values},
                     index=pd.Index(classes, name="class_name"))
    w["formula"] = f"N_train/(K*N_c) with N_train={N}, K={K}"
    w.to_csv(tb / "class_weights.csv")
    out["dist"], out["weights"] = dist, w

    # Summary table of the final report
    pass_ = qr[qr.technical_status == "PASS"]
    s = pd.DataFrame(index=pd.Index(classes, name="class_name"))
    s["candidates"] = qr.class_name.value_counts()
    s["technical_pass"] = pass_.class_name.value_counts()
    s["ai_reviewed"] = pass_[pass_.visual_status != "UNREVIEWED"].class_name.value_counts()
    for st in ("ACCEPT", "REJECT", "REVIEW", "UNREVIEWED"):
        s[st] = pass_[pass_.visual_status == st].class_name.value_counts()
    s["duplicates_removed"] = ex[ex.stage == "deduplication"].class_name.value_counts()
    s["over_cap_not_drawn"] = ex[ex.reason == "over_class_cap"].class_name.value_counts()
    s["selected"] = m.class_name.value_counts()
    s["train"], s["val"] = tr, va
    s = s.fillna(0).astype(int)
    s["class_weight"] = w.weight
    s.loc["TOTAL"] = s.sum(numeric_only=True)
    s.loc["TOTAL", "class_weight"] = np.nan
    s.to_csv(tb / "phase4_summary.csv")
    out["summary"] = s

    # Funnel
    fun = s.drop(index="TOTAL")[["candidates", "technical_pass", "ai_reviewed", "ACCEPT",
                                 "selected", "train", "val"]]
    fun.to_csv(tb / "funnel.csv")
    out["funnel"] = fun

    # Technical rejections (Phase 3 QC, unchanged)
    tech = qr[qr.technical_status == "FAIL"].groupby(["class_name", "technical_reason"]).size() \
        .unstack(fill_value=0).reindex(classes).fillna(0).astype(int)
    tech.to_csv(tb / "technical_rejections.csv")
    out["tech"] = tech

    # Visual rejection reasons (final decision per image)
    vr = pass_[pass_.visual_status == "REJECT"]
    rr = vr.groupby(["rejection_reason", "class_name"]).size().unstack(fill_value=0) \
        .reindex(columns=classes, fill_value=0)
    rr["total"] = rr.sum(axis=1)
    rr = rr.sort_values("total", ascending=False)
    rr.to_csv(tb / "visual_rejection_reasons.csv")
    out["reasons"] = rr

    # Label noise: what the wrong / unresolved images really were
    ln = vr[vr.rejection_reason.isin(["wrong_label", "unresolved_identity"])].copy()
    ln["confused_with"] = ln.confused_with.fillna("").replace("", "unknown")
    lns = ln.groupby(["class_name", "rejection_reason", "confused_with"]).size() \
        .rename("n").reset_index().sort_values(["class_name", "n"], ascending=[True, False])
    lns.to_csv(tb / "label_noise_summary.csv", index=False)
    out["label_noise"] = ln

    # ACCEPT decisions of rubric v1 that changed in Phase 4
    h = load_history(cfg).sort_values("event_id")
    first_acc = h[(h.review_round == "R1_ai_v1") & (h.updated_status == "ACCEPT")].image_id
    cur = qr.set_index("image_id")
    ch = cur.loc[cur.index.isin(first_acc), ["class_name", "visual_status", "rejection_reason",
                                               "confused_with", "review_round", "notes"]]
    ch = ch.rename(columns={"visual_status": "updated_status"}).assign(previous_status="ACCEPT")
    ch.to_csv(tb / "accept_changes_phase4.csv")
    out["changes"] = ch
    print(s.to_string())
    print("\nACCEPT(v1) -> now:", ch.groupby("class_name").updated_status.value_counts().to_dict())
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(cfg, t: dict) -> None:
    classes = cfg["classes"]
    x = np.arange(len(classes))
    s = t["summary"].drop(index="TOTAL")

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(x, s.candidates, color=COLORS, width=0.6)
    bar_labels(ax, bars)
    ax.set_xticks(x, classes)
    style(ax, "Initial Open Images candidates per class", ylabel="images")
    save(fig, cfg, "01_candidate_distribution.png")

    tech = t["tech"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(classes))
    for k, col in enumerate(tech.columns):
        bars = ax.bar(x, tech[col], bottom=bottom, color=["#666666", "#b3b3b3"][k % 2],
                      width=0.6, label=col, edgecolor="white", linewidth=2)
        bottom += tech[col].values
    for xi, v in zip(x, bottom):
        ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xticks(x, classes)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Technical QC rejections per class", ylabel="images")
    save(fig, cfg, "02_technical_rejections.png")

    rr = t["reasons"].drop(columns="total")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    left = np.zeros(len(rr))
    y = np.arange(len(rr))
    for k, cls in enumerate(classes):
        ax.barh(y, rr[cls], left=left, color=COLORS[k], label=cls, height=0.65,
                edgecolor="white", linewidth=1.5)
        left += rr[cls].values
    for yi, v in zip(y, left):
        ax.annotate(f"{v:.0f}", (v, yi), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.set_yticks(y, rr.index)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="lower right")
    style(ax, "Visual rejection reasons (final decision, rubric v2)", xlabel="images")
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    save(fig, cfg, "03_visual_rejection_reasons.png")

    d = t["dist"]
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - 0.18, d.train, width=0.34, color="#257de0", label="train")
    b2 = ax.bar(x + 0.18, d.val, width=0.34, color="#f47230", label="validation")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set_xticks(x, classes)
    ax.legend(frameon=False)
    style(ax, "Train / validation images per class (strategy D, cap 300)", ylabel="images")
    save(fig, cfg, "04_train_val_distribution.png")

    w = t["weights"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(x, w.weight, color=COLORS, width=0.6)
    bar_labels(ax, bars, "{:.2f}")
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.set_xticks(x, classes)
    style(ax, "Class weights from train split: N / (K * N_c)", ylabel="weight")
    save(fig, cfg, "05_class_weights.png")

    fun = t["funnel"]
    stages = ["candidates", "technical_pass", "ai_reviewed", "ACCEPT", "selected", "train"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(stages))
    for k, cls in enumerate(classes):
        ax.plot(xs, fun.loc[cls, stages], color=COLORS[k], linewidth=2, marker="o",
                markersize=6, label=cls)
    ax.set_xticks(xs, ["candidates", "technical\nPASS", "visually\nreviewed", "ACCEPT",
                       "selected", "train"])
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Data preparation funnel per class", ylabel="images")
    save(fig, cfg, "06_funnel.png")

    ln = t["label_noise"]
    top = ln.groupby(["class_name", "confused_with"]).size().rename("n").reset_index()
    fig, axes = plt.subplots(1, len(classes), figsize=(15, 4), sharex=False)
    for k, cls in enumerate(classes):
        ax = axes[k]
        d = top[top.class_name == cls].sort_values("n", ascending=True).tail(8)
        ax.barh(d.confused_with, d.n, color=COLORS[k], height=0.6)
        for yi, v in enumerate(d.n):
            ax.annotate(str(v), (v, yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8)
        style(ax, f"{cls}")
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID)
    fig.suptitle("Label noise: what wrong-label / unresolved images actually showed",
                 x=0.01, ha="left")
    save(fig, cfg, "07_label_noise_confusions.png")

    ch = t["changes"]
    tab = ch.groupby("class_name").updated_status.value_counts().unstack(fill_value=0) \
        .reindex(classes, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - 0.18, tab.get("ACCEPT", 0), width=0.34, color="#00b894", label="still ACCEPT")
    b2 = ax.bar(x + 0.18, tab.get("REJECT", 0), width=0.34, color="#ec4647", label="changed to REJECT")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set_xticks(x, classes)
    ax.legend(frameon=False)
    style(ax, "Re-check of the 250 rubric-v1 ACCEPT images (Phase 4)", ylabel="images")
    save(fig, cfg, "08_accept_recheck.png")


# ---------------------------------------------------------------------------
# Galleries (contain third-party photos: kept local, excluded from Git)
# ---------------------------------------------------------------------------
def galleries(cfg, per_page: int = 24) -> None:
    sp, fig_dir = p(cfg, "splits"), p(cfg, "figures")
    m = pd.read_csv(sp / "dataset_manifest.csv")
    for cls in cfg["classes"]:
        d = m[m.class_name == cls].sort_values(["split", "image_id"]).reset_index(drop=True)
        out = fig_dir / "final_review" / cls
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.png"):
            f.unlink()
        pages = (len(d) + per_page - 1) // per_page
        for k in range(pages):
            part = d.iloc[k * per_page:(k + 1) * per_page]
            items = [dict(crop=ROOT / r.file_path, label1=f"{r.image_id} [{r.split}]",
                          label2=str(r.title)[:34]) for r in part.itertuples()]
            render_grid(items, out / f"final_{cls}_{k + 1:02d}.png",
                        header=f"FINAL {cls}: page {k + 1}/{pages}  (n={len(d)})", cols=6, tile=220)
        print(cls, "final review pages:", pages)

    qr = pd.read_csv(sp / "quality_review.csv")
    qr["confused_with"] = qr.confused_with.fillna("").replace("", "unspecified")
    out = fig_dir / "label_noise_examples"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    for cls in cfg["classes"]:
        d = qr[(qr.class_name == cls) & (qr.rejection_reason == "wrong_label")]
        d = d.iloc[rng.permutation(len(d))[:24]]
        items = [dict(crop=ROOT / r.crop_path, label1=f"{r.image_id} -> {r.confused_with}",
                      label2=str(r.title)[:34]) for r in d.itertuples()]
        if items:
            render_grid(items, out / f"wrong_label_{cls}.png", cols=6, tile=220,
                        header=f"Labelled '{cls}' in Open Images but showing another object")
        acc = qr[(qr.class_name == cls) & (qr.visual_status == "ACCEPT")].sample(6, random_state=cfg["seed"])
        rej = qr[(qr.class_name == cls) & (qr.visual_status == "REJECT") &
                 (qr.technical_status == "PASS")].sample(6, random_state=cfg["seed"])
        items = [dict(crop=ROOT / r.crop_path, label1=f"ACCEPT {r.image_id[:8]}", label2="")
                 for r in acc.itertuples()]
        items += [dict(crop=ROOT / r.crop_path, label1=f"REJECT {r.image_id[:8]}",
                       label2=f"{r.rejection_reason} {r.confused_with if isinstance(r.confused_with, str) else ''}")
                  for r in rej.itertuples()]
        render_grid(items, out / f"accepted_vs_rejected_{cls}.png", cols=6, tile=220,
                    header=f"{cls}: top row ACCEPT, bottom row REJECT (random, seed {cfg['seed']})")


def main() -> None:
    cfg = load_config()
    t = tables(cfg)
    figures(cfg, t)
    galleries(cfg)


if __name__ == "__main__":
    main()

"""Orientation check, cropping, technical QC, contact sheets and review records.

Sub-commands:
  rotation-check  side-by-side figures: box on raw pixels vs. box after Rotation
  process         crop + technical QC for a list of images -> technical_qc.csv
  distributions   histograms of brightness / blur / aspect ratio
  sheets          contact sheets (pilot: photo+box+crop; full: crop grid)
  record          store review decisions for one contact sheet
  pilot-report    pilot_review.csv + pilot_summary.csv + figures
  queue           random review order for the full pool (pilot excluded)
  merge           combine technical + visual decisions -> quality_review.csv
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from common import ROOT, load_config, p, sha256_file  # noqa: E402

STATUSES = {"ACCEPT", "REJECT", "REVIEW", "UNREVIEWED"}
REASONS = {"wrong_label", "sliced", "cooked", "prepared_dish", "salad", "depiction",
           "severe_blur", "invalid_crop", "barely_visible", "ambiguous_identity",
           "mixed_content", "text_overlay", "processed_product", "too_small_px", "unavailable",
           # added in rubric v2 (Phase 4, after label noise was found in the source data)
           "texture_closeup", "unresolved_identity"}


# ---------------------------------------------------------------------------
# Orientation + cropping
# ---------------------------------------------------------------------------
def load_oriented(path: Path, rotation: float, rule: str) -> Image.Image:
    """Open a photo and apply exactly ONE orientation rule (never two)."""
    img = Image.open(path)
    img.load()
    img = img.convert("RGB")
    if rule == "rotation_column" and not pd.isna(rotation) and rotation != 0:
        img = img.rotate(rotation, expand=True)   # PIL rotates counter-clockwise
    elif rule == "exif":
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    # rule == "raw": pixels as stored in the file
    return img


def pixel_box(row, width: int, height: int) -> tuple[int, int, int, int]:
    """Normalized [0,1] box -> integer pixel box (left, top, right, bottom)."""
    x0 = max(0, math.floor(row.xmin * width))
    y0 = max(0, math.floor(row.ymin * height))
    x1 = min(width, math.ceil(row.xmax * width))
    y1 = min(height, math.ceil(row.ymax * height))
    return x0, y0, x1, y1


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian on a crop resized to short side 224 (scale-normalized)."""
    h, w = gray.shape
    s = 224 / min(h, w)
    g = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))),
                   interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def process_one(row, cfg: dict) -> dict:
    """Crop one candidate and compute technical QC values."""
    rule = cfg["orientation"]["rule"]
    src = p(cfg, "oi_images") / f"{row.image_id}.jpg"
    out = {"image_id": row.image_id, "class_name": row.class_name, "class_id": row.class_id}
    if not src.exists():
        return {**out, "technical_status": "FAIL", "technical_reason": "unavailable"}
    try:
        img = load_oriented(src, row.rotation, rule)
    except Exception as e:  # noqa: BLE001
        return {**out, "technical_status": "FAIL", "technical_reason": "unavailable",
                "notes": f"decode error: {e}"[:150]}
    W, H = img.size
    x0, y0, x1, y1 = pixel_box(row, W, H)
    out.update(original_width=W, original_height=H, raw_sha256=sha256_file(src),
               box_px=f"{x0},{y0},{x1},{y1}", crop_width=x1 - x0, crop_height=y1 - y0)
    if x1 <= x0 or y1 <= y0:
        return {**out, "technical_status": "FAIL", "technical_reason": "invalid_crop"}

    crop = img.crop((x0, y0, x1, y1))
    arr = np.asarray(crop)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    out.update(
        brightness=round(float(gray.mean()), 2),                 # 0 (black) .. 255 (white)
        contrast=round(float(gray.std()), 2),
        blur_laplacian_var=round(blur_score(gray), 2),
        aspect_ratio=round((x1 - x0) / (y1 - y0), 3),
        is_grayscale=bool(np.allclose(arr[..., 0], arr[..., 1], atol=2)
                          and np.allclose(arr[..., 1], arr[..., 2], atol=2)),
    )
    if min(x1 - x0, y1 - y0) < cfg["filters"]["min_crop_px"]:
        return {**out, "technical_status": "FAIL", "technical_reason": "too_small_px"}

    dst = p(cfg, "crops") / row.class_name / f"{row.image_id}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        crop.save(dst, "JPEG", quality=cfg["dataset"]["crop_jpeg_quality"])
    out.update(crop_path=str(dst.relative_to(ROOT)), crop_sha256=sha256_file(dst),
               technical_status="PASS", technical_reason="")
    return out


def cmd_process(cfg: dict, list_csv: str) -> None:
    assert cfg["orientation"]["rule"], "set orientation.rule in configs/data.yaml first"
    items = pd.read_csv(ROOT / list_csv)
    qc_path = p(cfg, "splits") / "technical_qc.csv"
    done = pd.read_csv(qc_path) if qc_path.exists() else pd.DataFrame(columns=["image_id"])
    todo = items[~items.image_id.isin(done.image_id)]          # resume support
    print(f"technical QC: {len(todo)} new, {len(done)} already processed")
    rows = [process_one(r, cfg) for r in todo.itertuples()]
    allqc = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if rows else done
    allqc.to_csv(qc_path, index=False)
    print(allqc.groupby(["class_name", "technical_status"]).size().unstack(fill_value=0))
    print("fail reasons:", allqc.technical_reason.fillna("").value_counts().to_dict())


# ---------------------------------------------------------------------------
# Rotation experiment
# ---------------------------------------------------------------------------
def draw_box(ax, img: Image.Image, row, title: str) -> None:
    W, H = img.size
    x0, y0, x1, y1 = pixel_box(row, W, H)
    ax.imshow(img)
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="red", linewidth=2.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def cmd_rotation_check(cfg: dict) -> None:
    rot = pd.read_csv(p(cfg, "pilot") / "rotation_check_sample.csv")
    pilot = pd.read_csv(p(cfg, "pilot") / "pilot_sample.csv")
    extra = pilot[pilot.rotation.notna() & (pilot.rotation != 0)]   # pilot non-zero too
    items = pd.concat([rot, extra]).drop_duplicates("image_id")
    items = items.sort_values(["rotation", "image_id"], na_position="last")
    out_dir = p(cfg, "figures") / "pilot" / "rotation_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_fig = 4
    for k in range(0, len(items), per_fig):
        chunk = items.iloc[k:k + per_fig]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(10, 4.2 * len(chunk)), squeeze=False)
        for i, r in enumerate(chunk.itertuples()):
            src = p(cfg, "oi_images") / f"{r.image_id}.jpg"
            raw = load_oriented(src, r.rotation, "raw")
            rotd = load_oriented(src, r.rotation, "rotation_column")
            draw_box(axes[i, 0], raw, r, f"RAW  {r.image_id} [{r.class_name}] Rotation={r.rotation}")
            draw_box(axes[i, 1], rotd, r, f"ROTATED by Rotation ({r.rotation})")
        fig.tight_layout()
        fig.savefig(out_dir / f"rotation_check_{k // per_fig + 1:02d}.png", dpi=70)
        plt.close(fig)
    print("figures:", len(list(out_dir.glob("*.png"))), "in", out_dir.relative_to(ROOT))


# ---------------------------------------------------------------------------
# Distributions (inspect BEFORE deciding anything about brightness/blur)
# ---------------------------------------------------------------------------
def cmd_distributions(cfg: dict) -> None:
    qc = pd.read_csv(p(cfg, "splits") / "technical_qc.csv")
    qc = qc[qc.technical_status == "PASS"]
    out_dir = p(cfg, "figures") / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, log in zip(axes, ["brightness", "blur_laplacian_var", "aspect_ratio"],
                            [False, True, True]):
        for cls in cfg["classes"]:
            v = qc.loc[qc.class_name == cls, col]
            ax.hist(np.log10(v.clip(lower=1e-3)) if log else v, bins=40, alpha=0.45, label=cls)
        ax.set_title(f"log10({col})" if log else col)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "technical_distributions.png", dpi=90)
    plt.close(fig)
    desc = qc.groupby("class_name")[["brightness", "blur_laplacian_var", "aspect_ratio",
                                     "crop_width", "crop_height"]].describe(
        percentiles=[0.01, 0.05, 0.5, 0.95]).T
    desc.to_csv(p(cfg, "tables") / "technical_distributions.csv")
    print(qc[["brightness", "blur_laplacian_var", "aspect_ratio"]].describe(
        percentiles=[0.01, 0.05, 0.5, 0.95]).round(2))


# ---------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------
def tile_label(i: int, r) -> str:
    flags = "".join(f for f, v in (("O", r.is_occluded), ("T", r.is_truncated),
                                   ("G", r.is_group_of)) if v == 1)
    return f"#{i} {r.image_id[:8]} {int(r.crop_width)}x{int(r.crop_height)} {flags}"


def cmd_sheets(cfg: dict, list_csv: str, prefix: str, mode: str, per_sheet: int,
               class_name: str | None = None) -> None:
    """mode='pilot': photo with box + crop. mode='crops': crop-only grid."""
    items = pd.read_csv(ROOT / list_csv)
    if class_name:
        items = items[items.class_name == class_name]
    qc = pd.read_csv(p(cfg, "splits") / "technical_qc.csv")
    items = items.drop(columns=[c for c in ("crop_width", "crop_height") if c in items]) \
                 .merge(qc[["image_id", "technical_status", "crop_path", "crop_width",
                            "crop_height"]], on="image_id", how="left")
    items = items[items.technical_status == "PASS"]          # failures need no visual check
    out_dir = p(cfg, "figures") / "contact_sheets" / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    cols = 3 if mode == "pilot" else 6
    for s, start in enumerate(range(0, len(items), per_sheet), 1):
        chunk = items.iloc[start:start + per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        width = cols * 2 if mode == "pilot" else cols
        fig, axes = plt.subplots(n_rows, width, figsize=(3.0 * width, 3.2 * n_rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        sheet_id = f"{prefix}_{s:03d}"
        for i, r in enumerate(chunk.itertuples(), 1):
            k = i - 1
            crop = Image.open(ROOT / r.crop_path)
            if mode == "pilot":
                ax_img, ax_crop = axes[k // cols, 2 * (k % cols)], axes[k // cols, 2 * (k % cols) + 1]
                img = load_oriented(p(cfg, "oi_images") / f"{r.image_id}.jpg", r.rotation,
                                    cfg["orientation"]["rule"])
                draw_box(ax_img, img, r, f"#{i} photo")
                ax_crop.imshow(crop)
                ax_crop.set_title(f"{tile_label(i, r)} [{r.class_name}]", fontsize=8)
            else:
                ax = axes[k // cols, k % cols]
                ax.imshow(crop)
                ax.set_title(tile_label(i, r), fontsize=8)
            index_rows.append({"sheet_id": sheet_id, "position": i, "image_id": r.image_id,
                               "class_name": r.class_name})
        labels = ", ".join(sorted(chunk.class_name.unique()))
        fig.suptitle(f"{sheet_id}  (labelled class: {labels})", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"{sheet_id}.png", dpi=60)
        plt.close(fig)
    idx_path = p(cfg, "splits") / "review" / "sheet_index.csv"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(index_rows)
    if idx_path.exists():
        old = pd.read_csv(idx_path)
        new = pd.concat([old[~old.sheet_id.isin(new.sheet_id)], new], ignore_index=True)
    new.to_csv(idx_path, index=False)
    print(f"{len(index_rows)} images on {s} sheets -> {out_dir.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Recording decisions (one call per viewed sheet)
# ---------------------------------------------------------------------------
def cmd_record(cfg: dict, sheet_id: str, default: str, sets: list[str],
               reviewer: str, method: str) -> None:
    """Every image on the sheet gets `default` unless overridden with
    --set "POS=STATUS[:reason[:note]]"."""
    idx = pd.read_csv(p(cfg, "splits") / "review" / "sheet_index.csv")
    sheet = idx[idx.sheet_id == sheet_id].copy()
    assert len(sheet), f"unknown sheet {sheet_id}"
    sheet["visual_status"], sheet["rejection_reason"], sheet["notes"] = default, "", ""
    for s in sets:
        pos, rest = s.split("=", 1)
        status, reason, note = (rest.split(":", 2) + ["", ""])[:3]
        assert status in STATUSES, status
        assert status != "REJECT" or reason in REASONS, f"bad reason {reason}"
        m = sheet.position == int(pos)
        assert m.any(), f"position {pos} not on sheet"
        sheet.loc[m, ["visual_status", "rejection_reason", "notes"]] = [status, reason, note]
    sheet["reviewer"], sheet["review_method"] = reviewer, method
    sheet["review_date"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    out = p(cfg, "splits") / "review" / f"visual_review_{reviewer}.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.sheet_id.eq(sheet_id)]               # re-recording replaces a sheet
    pd.concat([old, sheet], ignore_index=True).to_csv(out, index=False)
    print(sheet_id, sheet.visual_status.value_counts().to_dict())


# ---------------------------------------------------------------------------
# Merge + pilot report
# ---------------------------------------------------------------------------
def final_decisions(cfg: dict) -> pd.DataFrame:
    """One row per candidate: technical result + current visual decision.

    Rubric v2 (Phase 4): the visual decision is the LATEST event for the image in
    data/splits/review_history.csv (append-only log of all review rounds R1-R5).
    A human decision file, if it exists, still overrides the AI history.
    Technical failures override everything (those crops were never reviewed).
    """
    from review_history import current_status  # local import: avoids a cycle

    cand = pd.read_csv(p(cfg, "splits") / "candidates.csv")
    qc = pd.read_csv(p(cfg, "splits") / "technical_qc.csv").drop(columns=["class_name", "class_id"])
    df = cand.merge(qc, on="image_id", how="left")
    df["technical_status"] = df.technical_status.fillna("NOT_DOWNLOADED")

    cur = current_status(cfg).rename(columns={
        "updated_status": "visual_status", "reason": "rejection_reason"})
    cur = cur[["visual_status", "rejection_reason", "confused_with", "notes", "reviewer",
               "review_method", "review_round", "rubric_version", "review_date"]]
    df = df.merge(cur, left_on="image_id", right_index=True, how="left")

    hu_path = p(cfg, "splits") / "review" / "visual_review_human.csv"
    if hu_path.exists():
        hu = pd.read_csv(hu_path, dtype=str, keep_default_na=False) \
            .drop_duplicates("image_id", keep="last").set_index("image_id")
        m = df.image_id.isin(hu.index)
        ids = df.loc[m, "image_id"]
        df.loc[m, "visual_status"] = hu.loc[ids, "visual_status"].values
        df.loc[m, "rejection_reason"] = hu.loc[ids, "rejection_reason"].values
        df.loc[m, "notes"] = hu.loc[ids, "notes"].values
        df.loc[m, ["reviewer", "review_method"]] = ["human", "human_contact_sheet"]

    df["visual_status"] = df.visual_status.fillna("UNREVIEWED").replace("", "UNREVIEWED")
    for c in ["rejection_reason", "confused_with", "notes", "reviewer", "review_method",
              "review_round", "rubric_version", "review_date"]:
        df[c] = df[c].fillna("")

    # Technical failures override everything (they were never shown on sheets)
    fail = df.technical_status == "FAIL"
    df.loc[fail, "visual_status"] = "REJECT"
    df.loc[fail, "rejection_reason"] = df.loc[fail, "technical_reason"].fillna(
        "unavailable").replace("", "unavailable")
    df.loc[fail, ["reviewer", "review_method"]] = ["script", "automatic_technical"]
    nd = df.technical_status == "NOT_DOWNLOADED"
    df.loc[nd, ["visual_status", "rejection_reason"]] = ["UNREVIEWED", ""]
    return df


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    centre = (ph + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - half, centre + half


def cmd_pilot_report(cfg: dict) -> None:
    pilot = pd.read_csv(p(cfg, "pilot") / "pilot_sample.csv")[["image_id"]]
    df = final_decisions(cfg).merge(pilot, on="image_id")
    review_cols = ["image_id", "class_name", "class_id", "source_split", "landing_url",
                   "author", "license", "original_width", "original_height", "crop_width",
                   "crop_height", "box_px", "xmin", "xmax", "ymin", "ymax", "rotation",
                   "is_occluded", "is_truncated", "is_group_of", "technical_status",
                   "technical_reason", "visual_status", "rejection_reason", "reviewer",
                   "review_method", "ai_visual_status", "human_visual_status", "notes"]
    out = df[review_cols].rename(columns={"landing_url": "source_url", "box_px": "bounding_box_px"})
    out.insert(out.columns.get_loc("rotation") + 1, "exif_orientation", "absent")
    out.to_csv(p(cfg, "pilot") / "pilot_review.csv", index=False)

    pool = pd.read_csv(p(cfg, "splits") / "candidates.csv").class_name.value_counts()
    rows = []
    for cls in cfg["classes"]:
        d = df[df.class_name == cls]
        n = len(d)
        a, r = (d.visual_status == "ACCEPT").sum(), (d.visual_status == "REJECT").sum()
        v, u = (d.visual_status == "REVIEW").sum(), (d.visual_status == "UNREVIEWED").sum()
        lo, hi = wilson(a, n)                       # REVIEW counted as not accepted
        lo_opt, hi_opt = wilson(a + v, n)           # optimistic: REVIEW -> ACCEPT
        rows.append({"class_name": cls, "n": n, "accept": a, "reject": r, "review": v,
                     "unreviewed": u, "acceptance_rate": round(a / n, 3),
                     "wilson_low": round(lo, 3), "wilson_high": round(hi, 3),
                     "acceptance_rate_if_review_accepted": round((a + v) / n, 3),
                     "wilson_low_if_review_accepted": round(lo_opt, 3),
                     "pool": int(pool[cls]),
                     "est_usable": round(pool[cls] * a / n),
                     "est_usable_low": math.floor(pool[cls] * lo),
                     "est_usable_high": math.floor(pool[cls] * hi)})
    summ = pd.DataFrame(rows)
    summ.to_csv(p(cfg, "tables") / "pilot_summary.csv", index=False)
    reasons = (df[df.visual_status == "REJECT"].groupby(["class_name", "rejection_reason"])
               .size().unstack(fill_value=0).reindex(cfg["classes"], fill_value=0))
    reasons.to_csv(p(cfg, "tables") / "pilot_rejection_reasons.csv")
    print(summ.to_string(index=False))
    print(reasons)

    fig_dir = p(cfg, "figures") / "pilot"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(summ))
    ax.bar(x, summ.acceptance_rate, color="#4C72B0")
    ax.errorbar(x, summ.acceptance_rate, yerr=[summ.acceptance_rate - summ.wilson_low,
                                               summ.wilson_high - summ.acceptance_rate],
                fmt="none", ecolor="black", capsize=4)
    ax.set_xticks(x, summ.class_name)
    ax.set_ylim(0, 1)
    ax.set_ylabel("pilot acceptance rate (95% Wilson CI)")
    ax.set_title("Pilot: acceptance rate per class (n = 50 each)")
    fig.tight_layout()
    fig.savefig(fig_dir / "pilot_acceptance.png", dpi=110)
    plt.close(fig)
    if len(reasons.columns):
        ax = reasons.plot(kind="bar", stacked=True, figsize=(8, 4))
        ax.set_ylabel("rejected images")
        ax.set_title("Pilot: rejection reasons")
        plt.tight_layout()
        plt.savefig(fig_dir / "pilot_rejection_reasons.png", dpi=110)
        plt.close()


def cmd_queue(cfg: dict) -> None:
    """Random review order per class for the non-pilot pool (seeded, frozen)."""
    cand = pd.read_csv(p(cfg, "splits") / "candidates.csv").sort_values("image_id")
    pilot = set(pd.read_csv(p(cfg, "pilot") / "pilot_sample.csv").image_id)
    rest = cand[~cand.image_id.isin(pilot)]
    rng = np.random.default_rng(cfg["seed"])
    parts = []
    for cls in cfg["classes"]:
        d = rest[rest.class_name == cls].copy()
        d["review_order"] = rng.permutation(len(d)) + 1
        parts.append(d.sort_values("review_order"))
    q = pd.concat(parts)
    q.to_csv(p(cfg, "splits") / "review" / "review_queue.csv", index=False)
    print(q.class_name.value_counts().reindex(cfg["classes"]).to_dict())


def cmd_merge(cfg: dict) -> None:
    df = final_decisions(cfg)
    df.to_csv(p(cfg, "splits") / "quality_review.csv", index=False)
    print(pd.crosstab(df.class_name, df.visual_status).reindex(cfg["classes"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rotation-check")
    sp = sub.add_parser("process"); sp.add_argument("--list", required=True)
    sub.add_parser("distributions")
    ss = sub.add_parser("sheets")
    ss.add_argument("--list", required=True); ss.add_argument("--prefix", required=True)
    ss.add_argument("--mode", choices=["pilot", "crops"], default="crops")
    ss.add_argument("--per-sheet", type=int, default=30)
    ss.add_argument("--class-name", default=None)
    sr = sub.add_parser("record")
    sr.add_argument("--sheet", required=True); sr.add_argument("--default", default="ACCEPT")
    sr.add_argument("--set", action="append", default=[])
    sr.add_argument("--reviewer", default="claude_ai", choices=["claude_ai", "human"])
    sub.add_parser("pilot-report"); sub.add_parser("queue"); sub.add_parser("merge")
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "rotation-check":
        cmd_rotation_check(cfg)
    elif a.cmd == "process":
        cmd_process(cfg, a.list)
    elif a.cmd == "distributions":
        cmd_distributions(cfg)
    elif a.cmd == "sheets":
        cmd_sheets(cfg, a.list, a.prefix, a.mode, a.per_sheet, a.class_name)
    elif a.cmd == "record":
        method = "ai_contact_sheet" if a.reviewer == "claude_ai" else "human_contact_sheet"
        cmd_record(cfg, a.sheet, a.default, a.set, a.reviewer, method)
    elif a.cmd == "pilot-report":
        cmd_pilot_report(cfg)
    elif a.cmd == "queue":
        cmd_queue(cfg)
    elif a.cmd == "merge":
        cmd_merge(cfg)


if __name__ == "__main__":
    main()

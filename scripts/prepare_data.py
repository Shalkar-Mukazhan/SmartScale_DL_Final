"""Phase 3: Open Images metadata -> candidate pool -> pilot sample.

Steps (run all by default):
  metadata    download official CSVs and keep only rows we need
  candidates  apply box/image filters, keep ONE (largest) box per photo
  pilot       deterministic 50-per-class pilot + ~30 rotation-check images

Usage:
  python scripts/prepare_data.py                 # all steps
  python scripts/prepare_data.py --step pilot    # one step
"""
from __future__ import annotations

import argparse

import pandas as pd
import requests

from common import class_to_id, load_config, p, save_class_mapping, sha256_file

BOX_COLS = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax",
            "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]


# ---------------------------------------------------------------------------
# Step 1: metadata (streamed, so the 2.2 GB train CSV is never stored on disk)
# ---------------------------------------------------------------------------
def stream_lines(url: str):
    """Yield decoded text lines of a remote CSV without storing the whole file."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=False):
            yield line.decode("utf-8")


def verify_class_names(cfg: dict, meta_dir) -> None:
    """Check that our MIDs map to the expected official names."""
    text = requests.get(cfg["openimages"]["class_descriptions_url"], timeout=60).text
    (meta_dir / "oidv7-class-descriptions-boxable.csv").write_text(text, encoding="utf-8")
    official = dict(line.split(",", 1) for line in text.strip().splitlines())
    for cls, mid in cfg["openimages"]["mids"].items():
        print(f"  {cls:9s} {mid:11s} -> {official.get(mid)}")
        assert mid in official, f"MID {mid} not found in official boxable classes"


def filter_bbox_csv(url: str, mids: set[str], out) -> None:
    """Keep header + rows whose LabelName (3rd column) is one of our MIDs."""
    n_kept = 0
    with open(out, "w", encoding="utf-8") as f:
        for i, line in enumerate(stream_lines(url)):
            if i == 0 or line.split(",", 3)[2] in mids:
                f.write(line + "\n")
                n_kept += i > 0
    print(f"  {out.name}: kept {n_kept} boxes")


def filter_image_meta_csv(url: str, ids: set[str], out) -> None:
    """Keep header + rows whose ImageID (1st column, never quoted) is a candidate."""
    n_kept = 0
    with open(out, "w", encoding="utf-8") as f:
        for i, line in enumerate(stream_lines(url)):
            if i == 0 or line.split(",", 1)[0] in ids:
                f.write(line + "\n")
                n_kept += i > 0
    print(f"  {out.name}: kept {n_kept} image rows")


def step_metadata(cfg: dict) -> None:
    meta = p(cfg, "oi_meta")
    meta.mkdir(parents=True, exist_ok=True)
    verify_class_names(cfg, meta)
    mids = set(cfg["openimages"]["mids"].values())
    for split, url in cfg["openimages"]["bbox_urls"].items():
        out = meta / f"bbox_{split}_target.csv"
        if out.exists():
            print(f"  {out.name}: exists, skipped (delete to re-download)")
            continue
        filter_bbox_csv(url, mids, out)


def step_image_meta(cfg: dict, candidate_ids: set[str]) -> pd.DataFrame:
    """Image-level metadata (license, author, Rotation) for candidate photos."""
    meta = p(cfg, "oi_meta")
    frames = []
    for split, url in cfg["openimages"]["image_meta_urls"].items():
        out = meta / f"images_{split}_candidates.csv"
        if not out.exists():
            filter_image_meta_csv(url, candidate_ids, out)
        frames.append(pd.read_csv(out))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Step 2: candidate pool
# ---------------------------------------------------------------------------
def load_boxes(cfg: dict) -> pd.DataFrame:
    meta = p(cfg, "oi_meta")
    mid_to_cls = {m: c for c, m in cfg["openimages"]["mids"].items()}
    frames = []
    for split in cfg["openimages"]["bbox_urls"]:
        df = pd.read_csv(meta / f"bbox_{split}_target.csv", usecols=BOX_COLS)
        df["source_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.LabelName.isin(mid_to_cls)].copy()
    df["class_name"] = df.LabelName.map(mid_to_cls)
    df["box_w"] = df.XMax - df.XMin
    df["box_h"] = df.YMax - df.YMin
    df["box_area"] = df.box_w * df.box_h
    return df


def step_candidates(cfg: dict) -> pd.DataFrame:
    df = load_boxes(cfg)
    classes = cfg["classes"]
    f = cfg["filters"]

    # Image-level rule: drop photos that contain more than one target class
    n_cls = df.groupby("ImageID").class_name.nunique()
    multi_class_ids = set(n_cls[n_cls > 1].index)

    # Box-level rules, applied cumulatively so we can report a cascade
    cascade = [("0 all boxes", df)]
    d = df[(df.XMin >= 0) & (df.XMax <= 1) & (df.YMin >= 0) & (df.YMax <= 1)
           & (df.box_w > 0) & (df.box_h > 0)]
    cascade.append(("1 valid coordinates", d))
    d = d[d.IsDepiction != 1]
    cascade.append(("2 IsDepiction != 1", d))
    d = d[d.IsInside != 1]
    cascade.append(("3 IsInside != 1", d))
    d = d[~d.ImageID.isin(multi_class_ids)]
    cascade.append(("4 one target class per photo", d))
    d = d[(d.box_w >= f["min_box_frac"]) & (d.box_h >= f["min_box_frac"])]
    cascade.append((f"5 box w,h >= {f['min_box_frac']:.0%}", d))

    rows = []
    for name, s in cascade:
        for cls in classes:
            sc = s[s.class_name == cls]
            rows.append({"step": name, "class_name": cls,
                         "boxes": len(sc), "unique_images": sc.ImageID.nunique()})
    casc = pd.DataFrame(rows)
    out_t = p(cfg, "tables")
    out_t.mkdir(parents=True, exist_ok=True)
    casc.to_csv(out_t / "candidate_filter_cascade.csv", index=False)
    print(casc.pivot(index="step", columns="class_name", values="unique_images")[classes])

    # One crop per photo: largest eligible box; ties -> smaller XMin, then YMin
    n_eligible = d.groupby("ImageID").size().rename("n_eligible_boxes")
    n_target = df.groupby("ImageID").size().rename("n_target_boxes_in_image")
    best = (d.sort_values(["ImageID", "box_area", "XMin", "YMin"],
                          ascending=[True, False, True, True])
              .drop_duplicates("ImageID")
              .join(n_eligible, on="ImageID")
              .join(n_target, on="ImageID"))

    meta = step_image_meta(cfg, set(best.ImageID))
    best = best.merge(meta.drop(columns=["Subset"]), on="ImageID", how="left", validate="1:1")
    assert best.License.notna().all(), "missing image metadata for some candidates"

    tmpl = cfg["openimages"]["image_url_template"]
    cand = pd.DataFrame({
        "image_id": best.ImageID,
        "class_name": best.class_name,
        "class_id": best.class_name.map(class_to_id(cfg)),
        "source_split": best.source_split,
        "xmin": best.XMin, "xmax": best.XMax, "ymin": best.YMin, "ymax": best.YMax,
        "box_w": best.box_w.round(6), "box_h": best.box_h.round(6),
        "is_occluded": best.IsOccluded, "is_truncated": best.IsTruncated,
        "is_group_of": best.IsGroupOf, "is_depiction": best.IsDepiction,
        "is_inside": best.IsInside, "box_source": best.Source,
        "n_eligible_boxes": best.n_eligible_boxes,
        "n_target_boxes_in_image": best.n_target_boxes_in_image,
        "rotation": best.Rotation,
        "license": best.License, "author": best.Author,
        "author_profile_url": best.AuthorProfileURL, "title": best.Title,
        "original_url": best.OriginalURL, "landing_url": best.OriginalLandingURL,
        "original_size": best.OriginalSize, "original_md5": best.OriginalMD5,
        "cvdf_url": [tmpl.format(split=s, image_id=i)
                     for s, i in zip(best.source_split, best.ImageID)],
    }).sort_values("image_id").reset_index(drop=True)

    out = p(cfg, "splits") / "candidates.csv"
    cand.to_csv(out, index=False)
    print("\ncandidates per class:", cand.class_name.value_counts().reindex(classes).to_dict(),
          "| total:", len(cand))
    return cand


# ---------------------------------------------------------------------------
# Step 3: pilot sample (frozen BEFORE any image is looked at)
# ---------------------------------------------------------------------------
def step_pilot(cfg: dict) -> None:
    cand = pd.read_csv(p(cfg, "splits") / "candidates.csv")
    pc = cfg["pilot"]
    seed = cfg["seed"]
    out_dir = p(cfg, "pilot")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sort first so the sample does not depend on row order
    cand = cand.sort_values("image_id").reset_index(drop=True)
    pilot = (cand.groupby("class_name", group_keys=False, sort=True)
                 .sample(n=pc["n_per_class"], random_state=seed, replace=False))
    pilot = pilot.sort_values(["class_id", "image_id"])
    pilot_path = out_dir / "pilot_sample.csv"
    pilot.to_csv(pilot_path, index=False)

    # Rotation-check set: NOT in pilot; some non-zero and some missing Rotation
    rest = cand[~cand.image_id.isin(pilot.image_id)]
    nonzero = rest[rest.rotation.notna() & (rest.rotation != 0)]
    missing = rest[rest.rotation.isna()]
    rot = pd.concat([
        nonzero.sample(n=min(pc["n_rotation_check_nonzero"], len(nonzero)), random_state=seed),
        missing.sample(n=min(pc["n_rotation_check_nan"], len(missing)), random_state=seed),
    ]).sort_values("image_id")
    rot.to_csv(out_dir / "rotation_check_sample.csv", index=False)

    # Freeze record: hash of the sample file
    digest = sha256_file(pilot_path)
    (out_dir / "pilot_sample.sha256").write_text(f"{digest}  pilot_sample.csv\n")
    print("pilot per class:", pilot.class_name.value_counts().to_dict())
    print("pilot rotation values:", pilot.rotation.fillna(-1).value_counts().to_dict())
    print("rotation-check:", len(rot), "| pilot sha256:", digest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["all", "metadata", "candidates", "pilot"], default="all")
    args = ap.parse_args()
    cfg = load_config()
    print("class mapping ->", save_class_mapping(cfg))
    if args.step in ("all", "metadata"):
        step_metadata(cfg)
    if args.step in ("all", "candidates"):
        step_candidates(cfg)
    if args.step in ("all", "pilot"):
        step_pilot(cfg)


if __name__ == "__main__":
    main()

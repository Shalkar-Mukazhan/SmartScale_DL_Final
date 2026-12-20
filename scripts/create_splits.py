"""Select accepted images per class (strategy D), split 80/20 group-aware, copy files, validate.

Phase 4 version (rubric v2). Changes compared with the Phase 3 version:
  * per-class CAP instead of an exact balanced N: each class uses min(cap, eligible) images,
    so the smaller class (cucumber) does not force the other classes down;
  * duplicate clusters keep ONE eligible representative (the smallest ACCEPT image_id),
    even when the cluster "root" itself was rejected;
  * split groups = near-duplicate groups UNION same-Flickr-author groups, so photos from one
    photographer/session can never be on both sides of the split;
  * every candidate that is not used gets a row with its reason in data/splits/excluded.csv;
  * more validation checks (no REJECT/REVIEW/UNREVIEWED, technical PASS, author leakage, ...).

Only images with final visual_status == ACCEPT and technical_status == PASS are used.
UNREVIEWED images are never used.

Usage:
  python scripts/create_splits.py               # cap from configs/data.yaml (300)
  python scripts/create_splits.py --cap 300
  python scripts/create_splits.py --validate-only
"""
from __future__ import annotations

import argparse
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from common import ROOT, class_to_id, load_config, p, save_class_mapping, sha256_file  # noqa: E402

TRANSFORM = ("crop of the selected Open Images bounding box from the CVDF file "
             "(<=1024 px), raw pixel orientation (no Rotation, no EXIF), "
             "no resizing, saved as JPEG quality {q}")


class UnionFind:
    """Minimal union-find: connected components of 'must stay together' links."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path halving
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)         # deterministic root


# ---------------------------------------------------------------------------
# 1. Eligible pool + reasons for everything that is excluded
# ---------------------------------------------------------------------------
def load_all(cfg: dict) -> pd.DataFrame:
    qr = pd.read_csv(p(cfg, "splits") / "quality_review.csv", dtype={"rejection_reason": str})
    groups = pd.read_csv(p(cfg, "splits") / "groups.csv").fillna({"duplicate_of": ""})
    return qr.merge(groups, on="image_id", how="left")


def eligible_pool(cfg: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """ACCEPT + PASS, one representative per duplicate cluster. Returns (pool, exclusions)."""
    excl: list[dict] = []
    ok = (df.visual_status == "ACCEPT") & (df.technical_status == "PASS")
    pool = df[ok].copy()
    assert pool.group_id.notna().all(), "accepted image without group_id (run deduplicate.py)"

    # duplicate cluster = the image that duplicate_of points to (or itself)
    pool["dup_cluster"] = pool.duplicate_of.where(pool.duplicate_of != "", pool.image_id)
    pool = pool.sort_values("image_id")
    rep = pool.drop_duplicates("dup_cluster", keep="first").image_id    # smallest ACCEPT id
    for r in pool[~pool.image_id.isin(rep)].itertuples():
        kept = pool[(pool.dup_cluster == r.dup_cluster) & pool.image_id.isin(rep)].image_id.iloc[0]
        excl.append(dict(image_id=r.image_id, stage="deduplication", reason="duplicate",
                         detail=f"duplicate of {kept} (kept)"))
    pool = pool[pool.image_id.isin(rep)]

    # a near-duplicate group must not mix classes; if it does, drop the whole group
    mixed = pool.groupby("group_id").class_name.nunique()
    bad = set(mixed[mixed > 1].index)
    for r in pool[pool.group_id.isin(bad)].itertuples():
        excl.append(dict(image_id=r.image_id, stage="deduplication", reason="mixed_class_group",
                         detail=r.group_id))
    pool = pool[~pool.group_id.isin(bad)]
    return pool, excl


def add_split_groups(df: pd.DataFrame) -> pd.DataFrame:
    """split_group = near-duplicate group_id joined with 'same Flickr author'."""
    uf = UnionFind()
    for r in df.itertuples():
        uf.union(f"img:{r.image_id}", f"grp:{r.group_id}")
        if isinstance(r.author, str) and r.author.strip():
            uf.union(f"img:{r.image_id}", f"author:{r.author.strip()}")
    roots = {iid: uf.find(f"img:{iid}") for iid in df.image_id}
    names = {root: f"S{k:04d}" for k, root in enumerate(sorted(set(roots.values())), start=1)}
    return df.assign(split_group=df.image_id.map(lambda i: names[roots[i]]))


# ---------------------------------------------------------------------------
# 2. Strategy D selection: min(cap, available) per class
# ---------------------------------------------------------------------------
def select(df: pd.DataFrame, cap: int, seed: int, classes: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """Random selection of up to `cap` images per class, taking whole near-duplicate groups."""
    rng = np.random.default_rng(seed)
    chosen, excl = [], []
    for cls in classes:
        d = df[df.class_name == cls]
        if len(d) <= cap:                       # small class: use every eligible image
            chosen.append(d)
            continue
        gids = np.array(sorted(d.group_id.unique()))
        rng.shuffle(gids)
        sizes = d.groupby("group_id").size()
        picked, total = [], 0
        for g in gids:                          # whole groups until the cap is reached
            if total + sizes[g] <= cap:
                picked.append(g)
                total += sizes[g]
            if total == cap:
                break
        sel = d[d.group_id.isin(picked)]
        chosen.append(sel)
        for iid in d[~d.group_id.isin(picked)].image_id:
            excl.append(dict(image_id=iid, stage="selection", reason="over_class_cap",
                             detail=f"eligible but not drawn (cap {cap}, seed {seed})"))
    out = pd.concat(chosen).sort_values(["class_id", "image_id"]).reset_index(drop=True)
    return out, excl


def split(df: pd.DataFrame, seed: int, val_fraction: float) -> pd.DataFrame:
    """StratifiedGroupKFold on split_group: 1 fold of k=round(1/val_fraction) is validation."""
    k = round(1 / val_fraction)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(df, y=df.class_id, groups=df.split_group))
    df = df.copy()
    df["split"] = "train"
    df.loc[df.index[val_idx], "split"] = "val"
    return df


# ---------------------------------------------------------------------------
# 3. excluded.csv: every candidate that is NOT in the dataset, with its reason
# ---------------------------------------------------------------------------
def write_excluded(cfg: dict, all_df: pd.DataFrame, selected: pd.DataFrame,
                   extra: list[dict]) -> pd.DataFrame:
    extra_df = pd.DataFrame(extra, columns=["image_id", "stage", "reason", "detail"])
    rest = all_df[~all_df.image_id.isin(selected.image_id) &
                  ~all_df.image_id.isin(extra_df.image_id)].copy()
    rows = []
    for r in rest.itertuples():
        if r.technical_status == "NOT_DOWNLOADED":
            rows.append((r.image_id, "download", "not_downloaded", ""))
        elif r.technical_status == "FAIL":
            rows.append((r.image_id, "technical_qc", str(r.rejection_reason or "technical_fail"), ""))
        elif r.visual_status == "REJECT":
            rows.append((r.image_id, "visual_review", str(r.rejection_reason), str(r.notes or "")))
        elif r.visual_status == "REVIEW":
            rows.append((r.image_id, "visual_review", "unresolved_review", ""))
        elif r.visual_status == "UNREVIEWED":
            rows.append((r.image_id, "visual_review", "unreviewed",
                         "not reached: class quota met before this queue position"))
        else:
            rows.append((r.image_id, "other", "unknown", ""))
    excl = pd.concat([extra_df, pd.DataFrame(rows, columns=extra_df.columns)], ignore_index=True)
    meta = all_df.set_index("image_id")
    excl["class_name"] = excl.image_id.map(meta.class_name)
    excl["confused_with"] = excl.image_id.map(meta.confused_with).fillna("")
    excl["review_round"] = excl.image_id.map(meta.review_round).fillna("")
    excl["reviewer"] = excl.image_id.map(meta.reviewer).fillna("")
    excl = excl[["image_id", "class_name", "stage", "reason", "confused_with", "detail",
                 "review_round", "reviewer"]].sort_values(["class_name", "stage", "image_id"])
    excl.fillna("").replace("nan", "").to_csv(p(cfg, "splits") / "excluded.csv", index=False)
    assert len(excl) + len(selected) == len(all_df), "every candidate must be used or excluded"
    return excl


def copy_files(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Copy crops to data/processed/{train,val}/{class}/; remove stale files of earlier runs."""
    pattern = re.compile(r"^[0-9a-f]{16}\.jpg$")          # only files this script creates
    paths = []
    for r in df.itertuples():
        dst = p(cfg, r.split) / r.class_name / f"{r.image_id}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(ROOT / r.crop_path, dst)
        paths.append(str(dst.relative_to(ROOT)))
    df = df.assign(file_path=paths)
    keep = set(df.file_path)
    for split_name in ("train", "val"):
        for f in p(cfg, split_name).rglob("*.jpg"):
            rel = str(f.relative_to(ROOT))
            if rel not in keep and pattern.match(f.name):
                f.unlink()                                  # only our own copies, never raw data
    return df


def write_tables(cfg: dict, df: pd.DataFrame) -> None:
    sp = p(cfg, "splits")
    df[["image_id", "class_name", "class_id", "split", "group_id", "split_group", "file_path"]] \
        .to_csv(sp / "splits.csv", index=False)
    manifest = df.assign(
        source="Open Images V7 (CVDF mirror)",
        transformation=TRANSFORM.format(q=cfg["dataset"]["crop_jpeg_quality"]),
        orientation_rule=cfg["orientation"]["rule"],
        file_sha256=[sha256_file(ROOT / f) for f in df.file_path],
    )[["image_id", "class_name", "class_id", "split", "group_id", "split_group", "file_path",
       "file_sha256", "source", "source_split", "cvdf_url", "landing_url", "original_url",
       "author", "author_profile_url", "title", "license", "raw_sha256", "xmin", "xmax", "ymin",
       "ymax", "box_px", "original_width", "original_height", "crop_width", "crop_height",
       "is_occluded", "is_truncated", "is_group_of", "rotation", "orientation_rule",
       "transformation", "technical_status", "visual_status", "reviewer", "review_method",
       "review_round", "rubric_version", "notes"]]
    manifest.to_csv(sp / "dataset_manifest.csv", index=False)
    counts = df.groupby(["class_name", "split"]).size().unstack().reindex(cfg["classes"])
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(p(cfg, "tables") / "dataset_split_counts.csv")
    print(counts, "\ntotal:", df.split.value_counts().to_dict())


# ---------------------------------------------------------------------------
# 4. Validation (Step 12 checklist)
# ---------------------------------------------------------------------------
def validate(cfg: dict) -> bool:
    sp = p(cfg, "splits")
    m = pd.read_csv(sp / "dataset_manifest.csv")
    groups = pd.read_csv(sp / "groups.csv")
    dups = pd.read_csv(sp / "duplicates.csv")
    reval = pd.read_csv(sp / "dedup_revalidation.csv")
    qr = pd.read_csv(sp / "quality_review.csv").set_index("image_id")
    c2i = class_to_id(cfg)
    checks = {}
    checks["all files exist"] = all((ROOT / f).exists() for f in m.file_path)
    readable = True
    for f in m.file_path:
        try:
            with Image.open(ROOT / f) as im:
                im.verify()
        except Exception:  # noqa: BLE001
            readable = False
    checks["all files readable"] = readable
    checks["file hash matches manifest"] = all(sha256_file(ROOT / f) == h
                                               for f, h in zip(m.file_path, m.file_sha256))
    on_disk = {str(f.relative_to(ROOT)) for s in ("train", "val") for f in p(cfg, s).rglob("*.jpg")}
    checks["no extra files in processed/train|val"] = on_disk == set(m.file_path)
    checks["class_id matches class_name"] = bool((m.class_name.map(c2i) == m.class_id).all())
    checks["no missing labels"] = bool(m[["class_name", "class_id"]].notna().all().all())
    checks["class_ids valid"] = bool(m.class_id.isin(range(len(cfg["classes"]))).all())
    checks["folder matches class"] = bool((m.file_path.str.split("/").str[-2] == m.class_name).all())
    checks["folder matches split"] = bool((m.file_path.str.split("/").str[-3] == m.split).all())
    mapping = pd.read_json(sp / "class_mapping.json", typ="series")
    checks["class_mapping.json matches config"] = dict(mapping["class_to_id"]) == c2i
    checks["no image_id in both splits"] = m.groupby("image_id").split.nunique().max() == 1
    tr, va = m[m.split == "train"], m[m.split == "val"]
    checks["no exact duplicate file train/val"] = not set(tr.file_sha256) & set(va.file_sha256)
    checks["no exact duplicate raw photo train/val"] = not set(tr.raw_sha256) & set(va.raw_sha256)
    checks["no near-duplicate group crosses splits"] = m.groupby("group_id").split.nunique().max() == 1
    checks["no split_group crosses splits"] = m.groupby("split_group").split.nunique().max() == 1
    checks["no Flickr author in both splits"] = m.groupby("author").split.nunique().max() == 1
    split_of = m.set_index("image_id").split
    # pairs visually judged 'different' may cross; duplicate/related/unreviewed pairs may not
    for name, pairs, col in (("Phase 3 near-duplicate pair", dups, "visual_decision"),
                             ("Phase 4 extended near pair", reval, "decision")):
        c = pairs[pairs.image_id_a.isin(split_of.index) & pairs.image_id_b.isin(split_of.index)]
        c = c[c.image_id_a.map(split_of) != c.image_id_b.map(split_of)]
        risky = c[c[col].fillna("") != "different"]
        checks[f"no {name} (not judged 'different') crosses splits; "
               f"{len(c) - len(risky)} 'different' pairs do"] = len(risky) == 0
    cluster = groups.set_index("image_id").duplicate_of.fillna("")
    cl = m.image_id.map(lambda i: cluster.get(i, "") or i)    # cluster = duplicate_of or self
    checks["at most one image per confirmed-duplicate cluster"] = not cl.duplicated().any()
    checks["provenance documented"] = bool(m[["landing_url", "author", "license",
                                              "cvdf_url"]].notna().all().all())
    checks["all selected visual_status ACCEPT (no REJECT/REVIEW/UNREVIEWED)"] = bool(
        (qr.loc[m.image_id, "visual_status"] == "ACCEPT").all())
    checks["all selected technical PASS"] = bool((qr.loc[m.image_id, "technical_status"] == "PASS").all())
    checks["every selected image has a group"] = bool(m.image_id.isin(groups.image_id).all())
    excl = pd.read_csv(sp / "excluded.csv")
    checks["selected + excluded = all candidates"] = len(m) + len(excl) == len(qr)
    checks["no image both selected and excluded"] = not set(m.image_id) & set(excl.image_id)
    cap = cfg["dataset"]["cap_per_class"]
    checks[f"no class above cap {cap}"] = bool((m.class_name.value_counts() <= cap).all())
    # Smartphone test data independence. The protected directories are NOT listed or opened:
    # they will contain test photos later, and that must not make this validation fail.
    # Instead we check that the train/val manifest points only to Open Images crops.
    prot = tuple(d.rstrip("/") + "/" for d in cfg["protected_dirs"])
    allowed = tuple(f"{cfg['paths'][s].rstrip('/')}/" for s in ("train", "val"))
    checks["manifest contains no smartphone/protected paths"] = not any(
        f.startswith(prot) or "/private/" in f or "/test_public/" in f or "/stress_test/" in f
        for f in list(m.file_path) + list(m.get("crop_path", pd.Series(dtype=str))))
    checks["all dataset files under data/processed/{train,val}"] = bool(
        m.file_path.str.startswith(allowed).all())
    checks["all dataset images from Open Images"] = bool(
        (m.source == "Open Images V7 (CVDF mirror)").all())
    res = pd.DataFrame({"check": list(checks), "passed": [bool(v) for v in checks.values()]})
    res.to_csv(p(cfg, "tables") / "dataset_validation.csv", index=False)
    print(res.to_string(index=False))
    sample_grids(cfg, m)
    return bool(res.passed.all())


def sample_grids(cfg: dict, m: pd.DataFrame, n: int = 12) -> None:
    out = p(cfg, "figures") / "dataset_samples"
    out.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val"):
        fig, axes = plt.subplots(len(cfg["classes"]), n, figsize=(n * 1.6, len(cfg["classes"]) * 1.8))
        for i, cls in enumerate(cfg["classes"]):
            d = m[(m.split == split_name) & (m.class_name == cls)]
            d = d.sample(n=min(n, len(d)), random_state=cfg["seed"])
            for j in range(n):
                ax = axes[i, j]
                ax.axis("off")
                if j < len(d):
                    ax.imshow(Image.open(ROOT / d.file_path.iloc[j]))
            axes[i, 0].set_title(cls, fontsize=9, loc="left")
        fig.suptitle(f"{split_name}: random examples per class")
        fig.tight_layout()
        fig.savefig(out / f"{split_name}_samples.png", dpi=70)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=None, help="max images per class (strategy D)")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if not a.validate_only:
        cap = a.cap or cfg["dataset"]["cap_per_class"]
        cfg["dataset"]["cap_per_class"] = cap
        save_class_mapping(cfg)
        all_df = load_all(cfg)
        pool, excl = eligible_pool(cfg, all_df)
        print("eligible ACCEPT per class:",
              pool.class_name.value_counts().reindex(cfg["classes"]).fillna(0).astype(int).to_dict())
        df, excl_sel = select(pool, cap, cfg["seed"], cfg["classes"])
        for cls, n in df.class_name.value_counts().items():
            if n < 100:
                print(f"WARNING: class {cls} has only {n} images (< 100)")
        df = add_split_groups(df)
        df = split(df, cfg["seed"], cfg["dataset"]["val_fraction"])
        df = copy_files(cfg, df)
        write_tables(cfg, df)
        excluded = write_excluded(cfg, all_df, df, excl + excl_sel)
        print("excluded by stage:", excluded.stage.value_counts().to_dict())
    ok = validate(cfg)
    print("VALIDATION:", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()

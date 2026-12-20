"""Global de-duplication BEFORE the train/validation split.

1. Exact duplicates: identical SHA-256 of the raw photo or of the crop.
2. Near-duplicate candidates: perceptual hash (pHash, 64 bit) of crops and of full
   photos; pairs with Hamming distance <= threshold become candidates.
3. Candidate pairs are shown on contact sheets for VISUAL confirmation.
4. Groups: union-find over exact duplicates + all candidate pairs not judged
   "different" -> group_id. Related images then always stay in the same split.
5. Only confirmed duplicates are excluded (one representative per group is kept).

Sub-commands:
  hash      compute hashes + candidate pairs (+ pair contact sheets)
  record    store visual decisions for pairs:  --set PAIR_ID=duplicate|related|different
  groups    build group_id and the duplicate exclusion list
"""
from __future__ import annotations

import argparse

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from common import ROOT, load_config, p  # noqa: E402


def phash_int(path) -> int:
    """64-bit perceptual hash as a Python int (DCT of a 32x32 grayscale image)."""
    h = imagehash.phash(Image.open(path).convert("RGB"))
    return int(str(h), 16)


def hamming_pairs(hashes: np.ndarray, threshold: int) -> list[tuple[int, int, int]]:
    """All index pairs (i < j) with Hamming distance <= threshold (vectorized by rows)."""
    out = []
    h = hashes.astype(np.uint64)
    for i in range(len(h) - 1):
        x = np.bitwise_xor(h[i], h[i + 1:])
        # popcount of 64-bit integers via unpackbits on their 8 bytes
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero(d <= threshold)[0]:
            out.append((i, i + 1 + int(j), int(d[j])))
    return out


def cmd_hash(cfg: dict) -> None:
    qc = pd.read_csv(p(cfg, "splits") / "technical_qc.csv")
    qc = qc[qc.technical_status == "PASS"].sort_values("image_id").reset_index(drop=True)
    print("hashing", len(qc), "crops and photos ...")
    qc["crop_phash"] = [phash_int(ROOT / c) for c in qc.crop_path]
    qc["raw_phash"] = [phash_int(p(cfg, "oi_images") / f"{i}.jpg") for i in qc.image_id]
    qc[["image_id", "class_name", "raw_sha256", "crop_sha256", "crop_phash", "raw_phash"]] \
        .assign(crop_phash=lambda d: d.crop_phash.map(lambda v: f"{v:016x}"),
                raw_phash=lambda d: d.raw_phash.map(lambda v: f"{v:016x}")) \
        .to_csv(p(cfg, "splits") / "hashes.csv", index=False)

    thr = cfg["dedup"]["phash_candidate_threshold"]
    rows = []
    # exact duplicates (SHA-256)
    for col in ("raw_sha256", "crop_sha256"):
        for _, g in qc.groupby(col):
            ids = list(g.image_id)
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    rows.append((ids[a], ids[b], f"exact_{col.split('_')[0]}", 0))
    # near duplicates (pHash) on crops and on full photos
    for col, kind in (("crop_phash", "phash_crop"), ("raw_phash", "phash_photo")):
        hashes = np.array(qc[col].tolist(), dtype=np.uint64)
        for i, j, d in hamming_pairs(hashes, thr):
            rows.append((qc.image_id[i], qc.image_id[j], kind, d))

    pairs = pd.DataFrame(rows, columns=["image_id_a", "image_id_b", "match_type", "distance"])
    pairs = (pairs.sort_values("distance")
                  .groupby(["image_id_a", "image_id_b"], as_index=False)
                  .agg(match_type=("match_type", "+".join), distance=("distance", "min")))
    cls = qc.set_index("image_id").class_name
    pairs["class_a"], pairs["class_b"] = pairs.image_id_a.map(cls), pairs.image_id_b.map(cls)
    pairs.insert(0, "pair_id", [f"P{k:04d}" for k in range(1, len(pairs) + 1)])
    pairs["visual_decision"] = ""
    pairs.to_csv(p(cfg, "splits") / "duplicates.csv", index=False)
    print(f"candidate pairs: {len(pairs)}")
    print(pairs.match_type.value_counts().to_string())
    make_pair_sheets(cfg, pairs, qc.set_index("image_id").crop_path)


def make_pair_sheets(cfg: dict, pairs: pd.DataFrame, crop_path: pd.Series, per_sheet: int = 8):
    out = p(cfg, "figures") / "contact_sheets" / "duplicate_pairs"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        f.unlink()                                   # regenerate pair sheets only
    for s, start in enumerate(range(0, len(pairs), per_sheet), 1):
        chunk = pairs.iloc[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(6, 3 * len(chunk)), squeeze=False)
        for k, r in enumerate(chunk.itertuples()):
            for c, (iid, cl) in enumerate(((r.image_id_a, r.class_a), (r.image_id_b, r.class_b))):
                axes[k, c].imshow(Image.open(ROOT / crop_path[iid]))
                axes[k, c].set_title(f"{r.pair_id} {iid[:8]} [{cl}] {r.match_type} d={r.distance}",
                                     fontsize=7)
                axes[k, c].axis("off")
        fig.tight_layout()
        fig.savefig(out / f"duplicate_pairs_{s:03d}.png", dpi=70)
        plt.close(fig)
    print("pair sheets ->", out.relative_to(ROOT))


def cmd_record(cfg: dict, sets: list[str]) -> None:
    path = p(cfg, "splits") / "duplicates.csv"
    pairs = pd.read_csv(path, dtype={"visual_decision": str}).fillna({"visual_decision": ""})
    for s in sets:
        pid, decision = s.split("=")
        assert decision in {"duplicate", "related", "different"}, decision
        assert (pairs.pair_id == pid).any(), pid
        pairs.loc[pairs.pair_id == pid, "visual_decision"] = decision
    pairs["reviewer"] = np.where(pairs.visual_decision != "", "claude_ai", "")
    pairs.to_csv(path, index=False)
    print(pairs.visual_decision.replace("", "UNREVIEWED").value_counts().to_dict())


class UnionFind:
    """Minimal union-find (disjoint sets) to merge chains A~B, B~C into one group."""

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
            self.parent[max(ra, rb)] = min(ra, rb)


def cmd_groups(cfg: dict) -> None:
    hashes = pd.read_csv(p(cfg, "splits") / "hashes.csv")
    pairs = pd.read_csv(p(cfg, "splits") / "duplicates.csv").fillna({"visual_decision": ""})
    uf = UnionFind()
    for iid in hashes.image_id:
        uf.find(iid)
    # conservative grouping: every candidate pair not judged "different" is grouped
    linked = pairs[pairs.visual_decision != "different"]
    for r in linked.itertuples():
        uf.union(r.image_id_a, r.image_id_b)
    groups = pd.DataFrame({"image_id": hashes.image_id})
    groups["group_id"] = "G_" + groups.image_id.map(uf.find)
    groups["group_size"] = groups.groupby("group_id").image_id.transform("size")

    # exclusion: confirmed duplicates (exact SHA or visual 'duplicate'), keep smallest id
    dup = pairs[pairs.match_type.str.contains("exact") | (pairs.visual_decision == "duplicate")]
    uf2 = UnionFind()
    for r in dup.itertuples():
        uf2.union(r.image_id_a, r.image_id_b)
    excl = [i for i in set(dup.image_id_a) | set(dup.image_id_b) if uf2.find(i) != i]
    groups["duplicate_of"] = groups.image_id.map(lambda i: uf2.find(i) if i in excl else "")
    groups.to_csv(p(cfg, "splits") / "groups.csv", index=False)
    multi = groups[groups.group_size > 1]
    print(f"groups with >1 image: {multi.group_id.nunique()} ({len(multi)} images); "
          f"excluded as duplicates: {len(excl)}")
    unreviewed = (pairs.visual_decision == "").sum()
    if unreviewed:
        print(f"WARNING: {unreviewed} candidate pairs not visually reviewed (grouped conservatively)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hash")
    r = sub.add_parser("record"); r.add_argument("--set", action="append", default=[])
    sub.add_parser("groups")
    a = ap.parse_args()
    cfg = load_config()
    {"hash": lambda: cmd_hash(cfg), "record": lambda: cmd_record(cfg, a.set),
     "groups": lambda: cmd_groups(cfg)}[a.cmd]()


if __name__ == "__main__":
    main()

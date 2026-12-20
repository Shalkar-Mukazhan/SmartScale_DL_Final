"""Phase 10: private audit of the author's original iPhone photographs (read-only).

    python scripts/audit_phone_photos.py inventory     # hashes, EXIF facts, technical metrics, thumbnails
    python scripts/audit_phone_photos.py sheets        # numbered contact sheets for VISUAL review
    python scripts/audit_phone_photos.py verify        # originals unchanged? (SHA-256 vs inventory)

Source: <project>/test/ (git-ignored). Everything written goes to data/private/audit/
(git-ignored). Originals are only opened for reading: never renamed, moved, re-saved or
re-tagged. No model is run on these photographs.

Stable image id: "P" + the number in the iPhone file name (IMG_5740.HEIC -> P5740), so ids do
not change when photographs are added or the sort order changes.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # make `src` importable

import cv2                                                       # noqa: E402
import imagehash                                                 # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps            # noqa: E402

try:
    import pillow_heif                                           # HEIC support
    pillow_heif.register_heif_opener()
except ImportError:                                              # pragma: no cover
    pass

from src.utils import ROOT, sha256_file                          # noqa: E402

PHOTO_SUFFIXES = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
COMPANION_SUFFIXES = {".mov", ".mp4"}                            # Live Photo videos: not photographs
SYSTEM_FILES = {".DS_Store", "Thumbs.db"}
NEAR_DUP_DISTANCE = 6                                            # pHash Hamming distance (hint only)
THUMB_SIDE = 1024


def audit_dir(root: Path = ROOT) -> Path:
    return root / "data" / "private" / "audit"


def source_dir(root: Path = ROOT) -> Path:
    return root / "test"


def image_id(name: str) -> str:
    """Stable id from the camera file number: IMG_5740.HEIC -> P5740 (fallback: cleaned stem)."""
    m = re.search(r"(\d+)", Path(name).stem)
    return f"P{m.group(1)}" if m else "P_" + re.sub(r"[^A-Za-z0-9]", "_", Path(name).stem)


def exif_facts(img: Image.Image) -> dict:
    """Facts only (no coordinates are ever stored or printed)."""
    exif = img.getexif()
    sub = exif.get_ifd(0x8769)
    gps = exif.get_ifd(0x8825)
    dt = str(sub.get(36867) or exif.get(306) or "")
    subsec = str(sub.get(37521) or "").strip()
    return {"has_exif": bool(exif), "has_gps": bool(gps), "orientation": int(exif.get(0x0112, 1) or 1),
            "capture_datetime": dt, "capture_subsec": subsec,
            "camera_model": str(exif.get(0x0110) or "")}


def technical_metrics(rgb: Image.Image) -> dict:
    """Brightness / contrast / sharpness on a 1024-px grey copy (documented heuristics only)."""
    small = rgb.copy()
    small.thumbnail((THUMB_SIDE, THUMB_SIDE))
    grey = np.asarray(small.convert("L"), dtype=np.float32)
    return {"brightness_mean": round(float(grey.mean()), 1),          # 0..255
            "contrast_std": round(float(grey.std()), 1),
            "laplacian_var": round(float(cv2.Laplacian(grey, cv2.CV_32F).var()), 1),   # low = blurry
            "frac_overexposed": round(float((grey >= 250).mean()), 4),
            "frac_underexposed": round(float((grey <= 5).mean()), 4)}


def build_inventory(root: Path = ROOT) -> pd.DataFrame:
    src, out = source_dir(root), audit_dir(root)
    thumbs = out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(src.iterdir()):
        if not p.is_file() or p.name in SYSTEM_FILES:
            continue
        ext = p.suffix.lower()
        row = {"source_id": image_id(p.name), "original_filename": p.name,
               "relative_source_path": p.relative_to(root).as_posix(), "extension": ext.lstrip("."),
               "file_size_bytes": p.stat().st_size, "sha256": sha256_file(p),
               "file_kind": "photo" if ext in PHOTO_SUFFIXES else
                            "live_photo_video" if ext in COMPANION_SUFFIXES else "other"}
        if row["file_kind"] == "photo":
            try:
                with Image.open(p) as im:
                    row["image_format"] = im.format
                    row.update(exif_facts(im))
                    oriented = ImageOps.exif_transpose(im).convert("RGB")
                row.update(width=oriented.width, height=oriented.height, decode_status="ok")
                row.update(technical_metrics(oriented))
                row["phash"] = str(imagehash.phash(oriented))
                t = oriented.copy()
                t.thumbnail((THUMB_SIDE, THUMB_SIDE))
                t.save(thumbs / f"{row['source_id']}.jpg", quality=88)   # private review copy, no EXIF
            except Exception as e:                                       # noqa: BLE001
                row["decode_status"] = f"failed: {type(e).__name__}"
        rows.append(row)
    inv = pd.DataFrame(rows)
    if inv.source_id.duplicated().any():
        raise SystemExit(f"duplicate image ids: {inv.source_id[inv.source_id.duplicated()].tolist()}")
    # capture order: EXIF date+subseconds when available, else file name
    inv["_key"] = inv.capture_datetime.fillna("") + "." + inv.capture_subsec.fillna("").str.zfill(3)
    inv = inv.sort_values(["_key", "original_filename"], kind="stable").drop(columns="_key").reset_index(drop=True)
    inv.insert(1, "capture_order", range(1, len(inv) + 1))
    first = inv.groupby("sha256").source_id.transform("first")
    inv["exact_duplicate_of"] = [f if f != s else "" for f, s in zip(first, inv.source_id)]
    return inv


def near_duplicates(inv: pd.DataFrame, max_dist: int = NEAR_DUP_DISTANCE) -> pd.DataFrame:
    ok = inv[inv.phash.notna() & (inv.phash != "")]
    hashes = [(r.source_id, imagehash.hex_to_hash(r.phash), r.capture_order) for r in ok.itertuples()]
    rows = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = hashes[i][1] - hashes[j][1]
            if d <= max_dist:
                rows.append({"image_a": hashes[i][0], "image_b": hashes[j][0], "phash_distance": int(d),
                             "capture_gap": abs(hashes[i][2] - hashes[j][2]),
                             "note": "hint only - matched A/B/C/D photos are similar on purpose"})
    return pd.DataFrame(rows, columns=["image_a", "image_b", "phash_distance", "capture_gap", "note"])


# ------------------------------------------------------------------ contact sheets
def _font(size: int):
    for f in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_sheet(rows: list[dict], thumbs: Path, out: Path, header: str, cols: int = 4, tile: int = 430) -> None:
    """Numbered tiles; aspect ratio preserved; labels never overlap the photo."""
    lab_h, pad = 44, 10
    nrows = -(-len(rows) // cols)
    W, H = cols * (tile + pad) + pad, 46 + nrows * (tile + lab_h + pad)
    page = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(page)
    f_big, f_small, f_head = _font(22), _font(15), _font(22)
    d.text((pad, 10), header, fill=(0, 0, 0), font=f_head)
    for k, r in enumerate(rows):
        x, y = pad + (k % cols) * (tile + pad), 46 + (k // cols) * (tile + lab_h + pad)
        d.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(238, 240, 244))
        with Image.open(thumbs / f"{r['source_id']}.jpg") as im:
            im = im.copy()
        im.thumbnail((tile, tile))
        page.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        d.text((x, y + tile + 2), f"{r['source_id']}   #{r['capture_order']}", fill=(0, 0, 0), font=f_big)
        d.text((x, y + tile + 26), f"{r['original_filename']}  {r['width']}x{r['height']}  "
                                   f"{str(r.get('capture_datetime', ''))[11:19]}", fill=(90, 90, 90), font=f_small)
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out, quality=90)


def write_sheets(inv: pd.DataFrame, out_dir: Path, thumbs: Path, prefix: str, title: str, per_page: int = 12) -> int:
    ok = inv[inv.decode_status == "ok"].to_dict("records")
    pages = [ok[i:i + per_page] for i in range(0, len(ok), per_page)]
    for n, page in enumerate(pages, 1):
        render_sheet(page, thumbs, out_dir / f"{prefix}_{n:03d}.jpg",
                     f"{title} - page {n}/{len(pages)} - capture order {page[0]['capture_order']}-{page[-1]['capture_order']}")
    return len(pages)


def verify_originals(root: Path = ROOT) -> list[str]:
    inv = pd.read_csv(audit_dir(root) / "original_inventory.csv", dtype=str)
    problems = []
    for r in inv.itertuples():
        p = root / r.relative_source_path
        if not p.exists():
            problems.append(f"{r.source_id}: missing")
        elif sha256_file(p) != r.sha256:
            problems.append(f"{r.source_id}: CHANGED")
    current = {p.name for p in source_dir(root).iterdir() if p.is_file() and p.name not in SYSTEM_FILES}
    for extra in sorted(current - set(inv.original_filename)):
        problems.append(f"{extra}: new file not in the inventory")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inventory", "sheets", "verify"])
    args = ap.parse_args()
    out = audit_dir()
    if args.step == "inventory":
        inv = build_inventory()
        cols = ["source_id", "capture_order", "original_filename", "relative_source_path", "extension",
                "file_size_bytes", "sha256", "width", "height", "orientation", "capture_datetime", "capture_subsec",
                "image_format", "decode_status", "has_exif", "has_gps", "camera_model", "file_kind", "exact_duplicate_of"]
        inv[cols].to_csv(out / "original_inventory.csv", index=False)
        tech = ["source_id", "capture_order", "decode_status", "width", "height", "brightness_mean", "contrast_std",
                "laplacian_var", "frac_overexposed", "frac_underexposed", "phash", "exact_duplicate_of"]
        inv[tech].to_csv(out / "technical_audit.csv", index=False)
        near_duplicates(inv).to_csv(out / "duplicate_candidates.csv", index=False)
        print(f"{len(inv)} files, {(inv.decode_status == 'ok').sum()} decoded, "
              f"{(inv.exact_duplicate_of != '').sum()} exact duplicates -> data/private/audit/")
    elif args.step == "sheets":
        inv = pd.read_csv(out / "original_inventory.csv", dtype={"source_id": str})
        n = write_sheets(inv, out / "contact_sheets" / "all", out / "thumbs", "all_photos", "ALL PHOTOS")
        print(f"{n} contact sheets -> data/private/audit/contact_sheets/all/")
    else:
        problems = verify_originals()
        print("originals unchanged" if not problems else "\n".join(problems))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

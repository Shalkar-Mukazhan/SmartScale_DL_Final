"""Prepare the iPhone smartphone test set (main 2x2 series and mixed-product stress test).

Workflow (details in docs/capture_protocol.md):

  1. Copy ALL original photos from the iPhone (HEIC or JPEG, unchanged) into
         data/private/home/      main single-product series
         data/private/mixed/     mixed-product stress test (optional)
  2. python scripts/prepare_phone_test.py scan
         -> data/private/phone_work/inventory.csv        (numbers, capture time, hashes,
                                                          exact and near duplicates)
         -> data/private/phone_work/contact_sheets/*.png (number + file name on every photo)
         -> data/private/phone_work/labeling_template.csv (one row per physical object)
  3. The author fills labeling_template.csv by hand (true_label, the four file names,
     background, angle) and writes "yes" in human_confirmed for every checked row.
  4. python scripts/prepare_phone_test.py export
         -> data/test_public/images/<class>/<object_id>_<lighting>_<packaging>.jpg
            (orientation fixed, sRGB, metadata removed, longest side <= 1600 px)
         -> data/test_public/test_manifest.csv (with sha256)
         -> data/private/phone_work/privacy_check/*.png  (final privacy check sheets)
  5. Mixed stress test: `mixed-scan`, fill mixed_template.csv, `mixed-export`
         -> data/stress_test/images/, data/stress_test/stress_manifest.csv

Originals are only READ, never modified, renamed or deleted. Labels are never
guessed by a model: export refuses rows without human_confirmed = yes.
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # make `src` importable

import imagehash                                                    # noqa: E402
import pandas as pd                                                 # noqa: E402
from PIL import Image, ImageCms, ImageOps                           # noqa: E402

try:                                                                # HEIC/HEIF support
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:                                                 # pragma: no cover
    register_heif_opener = None

from src.testset import (CONDITIONS, OBJECT_ID_PATTERN, TestSetError, read_manifest,  # noqa: E402
                         validate_manifest)
from src.utils import CLASS_NAMES, ROOT, sha256_file, timestamp     # noqa: E402

PHOTO_SUFFIXES = {".heic", ".heif", ".jpg", ".jpeg"}
FILE_COLUMNS = {"normal_no_bag": ("normal", "none"),            # A
                "normal_transparent_bag": ("normal", "transparent"),   # B
                "low_no_bag": ("low", "none"),                   # C
                "low_transparent_bag": ("low", "transparent")}   # D
TEMPLATE_COLUMNS = ["object_id", "true_label", *FILE_COLUMNS, "background", "angle",
                    "human_confirmed", "notes"]
MIXED_COLUMNS = ["file", "true_labels", "lighting", "packaging", "background", "angle",
                 "human_confirmed", "notes"]
NEAR_DUPLICATE_DISTANCE = 6          # pHash Hamming distance, only a hint for manual review
MAX_PUBLIC_SIDE = 1600               # enough detail for evaluation, small files for GitHub
YES = {"yes", "y", "true", "1"}


def paths(root: Path = ROOT) -> dict[str, Path]:
    work = root / "data" / "private" / "phone_work"
    return {"home": root / "data" / "private" / "home", "mixed": root / "data" / "private" / "mixed",
            "work": work, "inventory": work / "inventory.csv",
            "template": work / "labeling_template.csv", "mixed_inventory": work / "mixed_inventory.csv",
            "mixed_template": work / "mixed_template.csv", "mapping": work / "public_mapping.csv",
            "test_dir": root / "data" / "test_public", "stress_dir": root / "data" / "stress_test"}


# ---------------------------------------------------------------------------
# Reading originals
# ---------------------------------------------------------------------------
def open_oriented(path: Path) -> Image.Image:
    """Open HEIC/JPEG and apply the EXIF orientation (rotate the pixels)."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).copy()


def capture_time(path: Path) -> str:
    """EXIF DateTimeOriginal (or DateTime), '' if not available."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            return str(exif.get_ifd(0x8769).get(36867) or exif.get(306) or "")
    except Exception:                                   # noqa: BLE001 - unreadable -> reported elsewhere
        return ""


def list_photos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)


def build_inventory(folder: Path) -> pd.DataFrame:
    """One row per original photo, sorted by capture time (then name), numbered 1..n."""
    rows = []
    for p in list_photos(folder):
        row = {"file": p.relative_to(folder).as_posix(), "format": p.suffix.lower().lstrip("."),
               "capture_time": capture_time(p), "sha256": sha256_file(p), "readable": True,
               "width": "", "height": "", "phash": ""}
        try:
            img = open_oriented(p)
            row.update(width=img.width, height=img.height, phash=str(imagehash.phash(img)))
        except Exception:                               # noqa: BLE001
            row["readable"] = False
        rows.append(row)
    inv = pd.DataFrame(rows, columns=["file", "format", "capture_time", "sha256", "readable",
                                      "width", "height", "phash"])
    inv = inv.sort_values(["capture_time", "file"], kind="stable").reset_index(drop=True)
    inv.insert(0, "photo_no", range(1, len(inv) + 1))
    # exact duplicates: identical bytes
    first = inv.groupby("sha256").file.transform("first")
    inv["exact_duplicate_of"] = [f if f != x else "" for f, x in zip(first, inv.file)]
    # possible near-duplicates (hint only - the matched photos A/B/C/D are similar on purpose)
    hashes = [imagehash.hex_to_hash(h) if h else None for h in inv.phash]
    near = []
    for i, h in enumerate(hashes):
        close = [f"{inv.file[j]} (d={h - hashes[j]})" for j in range(len(hashes))
                 if j != i and h is not None and hashes[j] is not None
                 and h - hashes[j] <= NEAR_DUPLICATE_DISTANCE and inv.sha256[j] != inv.sha256[i]]
        near.append("; ".join(close[:3]))
    inv["possible_near_duplicates"] = near
    return inv


def contact_sheets(inv: pd.DataFrame, folder: Path, out_dir: Path, title: str, per_page: int = 20) -> int:
    """Private contact sheets: 4 columns, so one row = one object if the order is A, B, C, D."""
    from sheets import render_grid                      # scripts/sheets.py (Pillow)
    thumbs = out_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    items = []
    for r in inv.itertuples():
        thumb = thumbs / f"{r.photo_no:04d}.jpg"
        if r.readable:
            img = open_oriented(folder / r.file).convert("RGB")
            img.thumbnail((400, 400))
            img.save(thumb, quality=85)
        else:
            Image.new("RGB", (200, 200), (200, 0, 0)).save(thumb)
        items.append({"crop": thumb, "label1": f"#{r.photo_no:03d}  {Path(r.file).name}",
                      "label2": f"{r.capture_time}{'  DUPLICATE' if r.exact_duplicate_of else ''}"})
    pages = 0
    for start in range(0, len(items), per_page):
        pages += 1
        render_grid(items[start:start + per_page], out_dir / f"{title}_{pages:02d}.png",
                    header=f"{title}: photos {start + 1}-{min(start + per_page, len(items))} "
                           f"of {len(items)} (PRIVATE)", cols=4, tile=260)
    return pages


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------
def scan(root: Path = ROOT, plan: dict[str, int] | None = None) -> pd.DataFrame:
    p = paths(root)
    p["home"].mkdir(parents=True, exist_ok=True)
    inv = build_inventory(p["home"])
    p["work"].mkdir(parents=True, exist_ok=True)
    inv.to_csv(p["inventory"], index=False)
    print(f"{len(inv)} photos found in data/private/home "
          f"({(~inv.readable).sum()} unreadable, {(inv.exact_duplicate_of != '').sum()} exact duplicates)")
    if len(inv):
        n = contact_sheets(inv, p["home"], p["work"] / "contact_sheets", "home")
        print(f"{n} contact sheet(s) in data/private/phone_work/contact_sheets/")
    write_template(inv, p["template"], plan)
    return inv


def write_template(inv: pd.DataFrame, path: Path, plan: dict[str, int] | None) -> None:
    """Draft labelling template, one row per planned physical object.

    File names are pre-filled ONLY when the number of usable photos equals 4 x the
    planned objects (shooting order A, B, C, D per object, classes in plan order).
    Otherwise a missing photo would shift every later row, so the file columns stay
    empty and must be filled by hand. Every row stays unconfirmed until checked.
    """
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (old.human_confirmed.str.lower().isin(YES)).any():
            print(f"{path.name} already contains confirmed rows: NOT overwritten")
            return
    plan = plan or {c: 10 for c in CLASS_NAMES}
    objects = [(f"{c}_{k:02d}", c) for c in plan for k in range(1, plan[c] + 1)]
    usable = inv[inv.readable & (inv.exact_duplicate_of == "")].file.tolist()
    prefill = len(usable) == 4 * len(objects)
    rows = []
    for i, (oid, label) in enumerate(objects):
        files = usable[4 * i: 4 * i + 4] if prefill else ["", "", "", ""]
        rows.append({"object_id": oid, "true_label": label, **dict(zip(FILE_COLUMNS, files)),
                     "background": "", "angle": "", "human_confirmed": "",
                     "notes": "draft from shooting order - CHECK" if prefill else ""})
    pd.DataFrame(rows, columns=TEMPLATE_COLUMNS).to_csv(path, index=False)
    if prefill:
        print(f"draft template with file names pre-filled in shooting order -> {path.name} (check every row!)")
    else:
        print(f"WARNING: {len(usable)} usable photos but plan needs {4 * len(objects)}; "
              "file columns left EMPTY (no automatic shifting). Fill them from the contact sheets.")


# ---------------------------------------------------------------------------
# export (anonymised public copies)
# ---------------------------------------------------------------------------
def to_public_jpeg(src: Path, dst: Path, max_side: int = MAX_PUBLIC_SIDE) -> None:
    """Orientation fixed -> sRGB -> RGB -> aspect-preserving downscale -> JPEG without metadata."""
    with Image.open(src) as original:
        icc = original.info.get("icc_profile")
        img = ImageOps.exif_transpose(original)          # rotate pixels BEFORE metadata removal
        if icc:                                          # iPhone uses Display P3 -> convert to sRGB
            try:
                img = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError):
                pass
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.LANCZOS)   # never upscales, keeps aspect ratio
        clean = Image.new("RGB", img.size)               # fresh image: carries no metadata
        clean.paste(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dst, format="JPEG", quality=92, optimize=True)   # no exif=, no icc_profile=


def metadata_problems(path: Path) -> list[str]:
    """Check an exported JPEG: decodable, and no EXIF/GPS/XMP/ICC or device strings."""
    problems = []
    try:
        with Image.open(path) as img:
            if img.format != "JPEG":
                problems.append("not JPEG")
            if len(img.getexif()):
                problems.append("EXIF present")
            for key in ("exif", "xmp", "icc_profile", "photoshop", "comment"):
                if img.info.get(key):
                    problems.append(f"{key} present")
            img.convert("RGB").load()
    except Exception as e:                               # noqa: BLE001
        return [f"cannot decode ({type(e).__name__})"]
    data = path.read_bytes()
    header, segment_problems = jpeg_header(data)
    problems += segment_problems
    # Text markers are searched only in the header (everything before the compressed pixels):
    # in the entropy-coded pixel data any 3 bytes such as b"GPS" occur by pure chance.
    for marker in (b"Exif\x00", b"GPS", b"iPhone", b"Apple", b"<x:xmpmeta", b"DateTime"):
        if marker in header:
            problems.append(f"byte marker {marker!r} found")
    return problems


ALLOWED_SEGMENTS = {0xE0: "APP0 JFIF", 0xDB: "DQT", 0xC0: "SOF0", 0xC2: "SOF2", 0xC4: "DHT",
                    0xDD: "DRI"}


def jpeg_header(data: bytes) -> tuple[bytes, list[str]]:
    """Header bytes up to the start of scan, and any segment that could carry metadata.

    Only the segments Pillow needs to write a plain JPEG are allowed: APP1 (EXIF/XMP),
    APP2 (ICC), APP13 (Photoshop/IPTC), COM (comment) and any other APPn are refused,
    and so is data after the end-of-image marker.
    """
    problems = []
    if data[:2] != b"\xff\xd8":
        return data, ["not a JPEG start marker"]
    p = 2
    while p + 4 <= len(data):
        if data[p] != 0xFF:
            return data, ["malformed JPEG header"]
        marker = data[p + 1]
        length = int.from_bytes(data[p + 2:p + 4], "big")
        if marker == 0xDA:                                  # start of scan: header ends here
            if not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
                problems.append("data after end of image")
            return data[:p + 2 + length], problems
        if marker not in ALLOWED_SEGMENTS:
            problems.append(f"metadata segment 0x{marker:02X} present")
        elif marker == 0xE0 and not data[p + 4:p + 9] == b"JFIF\x00":
            problems.append("APP0 is not JFIF")
        p += 2 + length
    return data, problems + ["no start of scan"]


def check_template(t: pd.DataFrame, inv_files: set[str]) -> list[str]:
    problems = []
    missing_cols = [c for c in TEMPLATE_COLUMNS if c not in t.columns]
    if missing_cols:
        return [f"template lacks columns {missing_cols}"]
    used = []
    for r in t.itertuples():
        tag = f"row object_id={r.object_id or '?'}"
        if r.human_confirmed.strip().lower() not in YES:
            problems.append(f"{tag}: not confirmed (human_confirmed must be 'yes')")
        if r.true_label not in CLASS_NAMES:
            problems.append(f"{tag}: invalid true_label '{r.true_label}'")
        m = OBJECT_ID_PATTERN.match(r.object_id)
        if not m or m.group(1) != r.true_label:
            problems.append(f"{tag}: object_id must be <true_label>_NN, e.g. {r.true_label}_01")
        for col in FILE_COLUMNS:
            f = getattr(r, col).strip()
            if not f:
                problems.append(f"{tag}: {col} is empty")
            elif f not in inv_files:
                problems.append(f"{tag}: {col} file '{f}' not found in the inventory")
            used.append(f)
        if not r.background.strip() or not r.angle.strip():
            problems.append(f"{tag}: background and angle are required")
    dup_objects = t.object_id[t.object_id.duplicated()].tolist()
    if dup_objects:
        problems.append(f"object_id used in more than one row: {dup_objects}")
    dup_files = sorted({f for f in used if f and used.count(f) > 1})
    if dup_files:
        problems.append(f"photo assigned more than once: {dup_files}")
    return problems


def archive_existing(folder: Path, work: Path, name: str) -> None:
    """Move an earlier unfrozen export into data/private/phone_work/old_exports/ (never delete)."""
    if folder.exists() and any(folder.iterdir()):
        target = work / "old_exports" / f"{name}_{timestamp().replace(':', '')}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(target))


def export(root: Path = ROOT, replace_unfrozen: bool = False, min_images: int = 200,
           known_hashes: set[str] | None = None) -> pd.DataFrame:
    p = paths(root)
    if (p["test_dir"] / "FREEZE.json").exists():
        raise SystemExit("data/test_public is FROZEN: export refused (a freeze is final).")
    images_dir = p["test_dir"] / "images"
    if (images_dir.exists() and any(images_dir.rglob("*.jpg"))) or (p["test_dir"] / "test_manifest.csv").exists():
        if not replace_unfrozen:
            raise SystemExit("an unfrozen export already exists; use --replace-unfrozen to archive it "
                             "to data/private/phone_work/old_exports/ and export again")
        archive_existing(p["test_dir"], p["work"], "test_public")
    t = pd.read_csv(p["template"], dtype=str, keep_default_na=False)
    inv = pd.read_csv(p["inventory"], dtype=str, keep_default_na=False)
    problems = check_template(t, set(inv.file))
    if problems:
        raise TestSetError(problems)

    rows, mapping = [], []
    for r in t.itertuples():
        for col, (lighting, packaging) in FILE_COLUMNS.items():
            image_id = f"{r.object_id}_{lighting}_{packaging}"
            rel = f"data/test_public/images/{r.true_label}/{image_id}.jpg"
            to_public_jpeg(p["home"] / getattr(r, col), root / rel)
            issues = metadata_problems(root / rel)
            if issues:
                raise TestSetError([f"{image_id}: metadata check failed: {issues}"])
            rows.append({"image_id": image_id, "file_path": rel, "true_label": r.true_label,
                         "object_id": r.object_id, "lighting": lighting, "packaging": packaging,
                         "background": r.background.strip(), "angle": r.angle.strip(),
                         "sha256": sha256_file(root / rel),          # hash of the FINAL file
                         "condition": CONDITIONS[(lighting, packaging)],
                         "composition": "single_instance", "human_confirmed": "true"})
            mapping.append({"image_id": image_id, "original_file": getattr(r, col)})
    m = pd.DataFrame(rows)
    (p["test_dir"]).mkdir(parents=True, exist_ok=True)
    m.to_csv(p["test_dir"] / "test_manifest.csv", index=False)
    pd.DataFrame(mapping).to_csv(p["mapping"], index=False)      # PRIVATE link to originals
    privacy_sheets(m, root, p["work"] / "privacy_check")
    remaining = validate_manifest(m, root, min_images, known_hashes)
    print(f"exported {len(m)} photographs of {m.object_id.nunique()} objects")
    if remaining:
        print("validation problems (not frozen):\n  - " + "\n  - ".join(remaining))
    else:
        print("validation PASSED - check the privacy sheets, then run scripts/freeze_test_set.py")
    return m


def privacy_sheets(m: pd.DataFrame, root: Path, out_dir: Path) -> None:
    """Contact sheets of the PUBLIC copies for the final manual privacy check."""
    from sheets import render_grid
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [{"crop": root / r.file_path, "label1": r.image_id, "label2": r.background}
             for r in m.itertuples()]
    for k, start in enumerate(range(0, len(items), 20), 1):
        render_grid(items[start:start + 20], out_dir / f"privacy_check_{k:02d}.png",
                    header="PRIVACY CHECK: no faces, documents, addresses, labels, receipts?",
                    cols=4, tile=260)


# ---------------------------------------------------------------------------
# Mixed-product stress test (separate from the main single-label test set)
# ---------------------------------------------------------------------------
def mixed_scan(root: Path = ROOT) -> pd.DataFrame:
    p = paths(root)
    p["mixed"].mkdir(parents=True, exist_ok=True)
    inv = build_inventory(p["mixed"])
    p["work"].mkdir(parents=True, exist_ok=True)
    inv.to_csv(p["mixed_inventory"], index=False)
    if len(inv):
        contact_sheets(inv, p["mixed"], p["work"] / "contact_sheets", "mixed")
    if not p["mixed_template"].exists():
        pd.DataFrame([{"file": f, "true_labels": "", "lighting": "normal", "packaging": "none",
                       "background": "", "angle": "", "human_confirmed": "", "notes": ""}
                      for f in inv.file], columns=MIXED_COLUMNS).to_csv(p["mixed_template"], index=False)
    print(f"{len(inv)} mixed photos; fill true_labels like 'tomato;cucumber' in mixed_template.csv")
    return inv


def mixed_export(root: Path = ROOT, replace_unfrozen: bool = False) -> pd.DataFrame:
    p = paths(root)
    manifest = p["stress_dir"] / "stress_manifest.csv"
    if manifest.exists() and not replace_unfrozen:
        raise SystemExit("stress_manifest.csv exists; use --replace-unfrozen to archive and redo")
    if manifest.exists():
        archive_existing(p["stress_dir"], p["work"], "stress_test")
    t = pd.read_csv(p["mixed_template"], dtype=str, keep_default_na=False)
    problems = []
    for r in t.itertuples():
        labels = [x.strip() for x in r.true_labels.split(";") if x.strip()]
        if r.human_confirmed.strip().lower() not in YES:
            problems.append(f"{r.file}: not confirmed")
        if len(labels) < 2 or not set(labels) <= set(CLASS_NAMES) or len(set(labels)) != len(labels):
            problems.append(f"{r.file}: true_labels must list 2+ different classes separated by ';'")
        if not (p["mixed"] / r.file).exists():
            problems.append(f"{r.file}: original not found")
    if problems:
        raise TestSetError(problems)
    rows = []
    for k, r in enumerate(t.itertuples(), 1):
        image_id = f"mixed_{k:02d}"
        rel = f"data/stress_test/images/{image_id}.jpg"
        to_public_jpeg(p["mixed"] / r.file, root / rel)
        issues = metadata_problems(root / rel)
        if issues:
            raise TestSetError([f"{image_id}: metadata check failed: {issues}"])
        labels = ";".join(sorted(x.strip() for x in r.true_labels.split(";") if x.strip()))
        rows.append({"image_id": image_id, "file_path": rel, "true_labels": labels,
                     "n_products": labels.count(";") + 1, "lighting": r.lighting,
                     "packaging": r.packaging, "background": r.background, "angle": r.angle,
                     "sha256": sha256_file(root / rel)})
    out = pd.DataFrame(rows)
    out.to_csv(manifest, index=False)
    print(f"exported {len(out)} mixed-product photos to data/stress_test/ (NOT part of the main test)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["scan", "export", "mixed-scan", "mixed-export"])
    ap.add_argument("--plan", default="apple:10,banana:10,orange:10,tomato:10,cucumber:10",
                    help="planned physical objects per class in shooting order")
    ap.add_argument("--replace-unfrozen", action="store_true",
                    help="archive an earlier UNFROZEN export and export again")
    args = ap.parse_args()
    plan = {k: int(v) for k, v in (x.split(":") for x in args.plan.split(","))}
    if set(plan) - set(CLASS_NAMES):
        raise SystemExit(f"unknown class in --plan: {set(plan) - set(CLASS_NAMES)}")
    try:
        if args.step == "scan":
            scan(plan=plan)
        elif args.step == "export":
            export(replace_unfrozen=args.replace_unfrozen)
        elif args.step == "mixed-scan":
            mixed_scan()
        else:
            mixed_export(replace_unfrozen=args.replace_unfrozen)
    except TestSetError as e:
        print(e)
        print("\nNothing was frozen. Fix the template and run again.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

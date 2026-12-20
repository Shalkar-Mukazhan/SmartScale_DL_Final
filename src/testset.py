"""One validator for the smartphone test set, used in three places:

  1. scripts/freeze_test_set.py  - before FREEZE.json is written,
  2. src/preflight.py            - before any training run,
  3. src/evaluate.py test        - before the final test inference.

Expected layout (all paths relative to the project root):

  data/test_public/test_manifest.csv
  data/test_public/FREEZE.json                      (written by the freeze step)
  data/test_public/images/<class>/<file>.jpg

Study design, revised 2026-12-20 (docs/analysis_plan.md, before any training): a photograph may
show one or several instances of ONE class (composition single_instance / multiple_same_class).
Lighting/packaging are supplementary metadata ("unknown"/"other" allowed). object_id is the
physical product, or "unknown" when identity cannot be established; matched A-D series are
optional (series_id) and are no longer required for inclusion.

Every problem is collected (with the image_id) and raised together in one
TestSetError, so the author sees the complete list at once. Explicit exceptions
are used instead of `assert`, because Python can disable asserts (python -O).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath

import pandas as pd
from PIL import Image

from src.utils import CLASS_NAMES, ROOT, sha256_file

MIN_TEST_IMAGES = 200                     # instructor requirement (at least, not exactly)
REQUIRED_COLUMNS = ["image_id", "file_path", "true_label", "object_id",
                    "lighting", "packaging", "background", "angle", "sha256",
                    "composition", "human_confirmed"]
ALLOWED = {"lighting": {"normal", "low", "unknown"},
           "packaging": {"none", "transparent", "other", "unknown"},
           "composition": {"single_instance", "multiple_same_class"},
           "human_confirmed": {"true", "yes"}}
UNKNOWN_OBJECT = "unknown"
# The 2 x 2 condition codes; photos outside them (unknown/other) get condition "unknown"
CONDITIONS = {("normal", "none"): "A", ("normal", "transparent"): "B",
              ("low", "none"): "C", ("low", "transparent"): "D"}
OBJECT_ID_PATTERN = re.compile(r"^(apple|banana|orange|tomato|cucumber)_(\d{2,3})$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}
PUBLIC_IMAGES = PurePosixPath("data/test_public/images")


class TestSetError(RuntimeError):
    """The smartphone test set is invalid; carries the full list of problems."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("smartphone test set is INVALID:\n  - " + "\n  - ".join(problems))


def test_dir(root: Path = ROOT) -> Path:
    return root / "data" / "test_public"


def read_manifest(path: Path) -> pd.DataFrame:
    """All columns as strings, so ids such as '01' keep their leading zeros."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def train_val_hashes(root: Path = ROOT) -> set[str]:
    """SHA-256 of every training/validation crop and of its original photo."""
    m = pd.read_csv(root / "data" / "splits" / "dataset_manifest.csv", dtype=str,
                    usecols=["file_sha256", "raw_sha256"])
    return set(m.file_sha256) | set(m.raw_sha256)


# ---------------------------------------------------------------------------
# Individual checks (each returns a list of problem strings)
# ---------------------------------------------------------------------------
def check_columns_and_values(m: pd.DataFrame, min_images: int) -> list[str]:
    missing = [c for c in REQUIRED_COLUMNS if c not in m.columns]
    if missing:
        return [f"manifest lacks required columns: {missing}"]
    problems = []
    if len(m) < min_images:
        problems.append(f"only {len(m)} photographs; at least {min_images} are required")
    for col in REQUIRED_COLUMNS:
        empty = m.loc[m[col].str.strip() == "", "image_id"].tolist()
        if empty:
            problems.append(f"empty {col} for image_id(s) {empty[:10]}")
    bad = m.loc[~m.true_label.isin(CLASS_NAMES), "image_id"].tolist()
    if bad:
        problems.append(f"unknown true_label for {bad[:10]}")
    absent = sorted(set(CLASS_NAMES) - set(m.true_label))
    if absent:
        problems.append(f"classes without any photograph: {absent}")
    for col, allowed in ALLOWED.items():
        bad = m.loc[~m[col].str.strip().str.lower().isin(allowed), "image_id"].tolist()
        if bad:
            problems.append(f"invalid {col} (allowed {sorted(allowed)}) for {bad[:10]}")
    for col in ["image_id", "file_path", "sha256"]:
        dup = m.loc[m[col].duplicated(keep=False) & (m[col] != ""), "image_id"].tolist()
        if dup:
            problems.append(f"duplicate {col} for image_id(s) {dup[:10]}")
    return problems


def condition_of(lighting: str, packaging: str) -> str:
    return CONDITIONS.get((lighting, packaging), "unknown")


def check_objects(m: pd.DataFrame) -> list[str]:
    """Named physical objects: format, one class per object; named series: matched A-D.

    object_id "unknown" = identity not established (never split into invented objects).
    Balanced A-D per object is NOT required for inclusion (revised design, 2026-12-20).
    """
    problems = []
    named = m[m.object_id.str.strip() != UNKNOWN_OBJECT]
    for oid, g in named.groupby("object_id"):
        match = OBJECT_ID_PATTERN.match(oid)
        if not match:
            problems.append(f"object_id '{oid}' must look like apple_01 or be 'unknown' "
                            f"({g.image_id.tolist()[:4]})")
            continue
        labels = set(g.true_label)
        if len(labels) > 1:
            problems.append(f"object_id {oid} is used for different products {sorted(labels)}")
        elif match.group(1) not in labels:
            problems.append(f"object_id {oid} does not match its true_label {sorted(labels)}")
        if "series_id" in g.columns:
            problems += check_series(oid, g)
    if "series_id" in m.columns:
        orphan = m[(m.object_id.str.strip() == UNKNOWN_OBJECT) & series_ids(m).ne("")]
        if len(orphan):
            problems.append(f"series_id needs a known object_id: {orphan.image_id.tolist()[:10]}")
    return problems


def series_ids(m: pd.DataFrame) -> pd.Series:
    if "series_id" not in m.columns:
        return pd.Series("", index=m.index)
    return m.series_id.fillna("").astype(str).str.strip()


def check_series(oid: str, g: pd.DataFrame) -> list[str]:
    """series_id = <object_id>_sNN: one genuine matched setup of ONE physical object.

    Each named series must contain A, B, C and D (otherwise it is not a matched series:
    leave series_id empty). Photos with an empty series_id are unmatched and are used only
    in descriptive condition summaries, never in paired condition comparisons.
    """
    problems = []
    sid = series_ids(g)
    for s, gs in g[sid != ""].groupby(sid[sid != ""]):
        if not re.fullmatch(rf"{re.escape(oid)}_s\d{{2}}", s):
            problems.append(f"series_id '{s}' must look like {oid}_s01 ({gs.image_id.tolist()[:4]})")
            continue
        present = {CONDITIONS.get((r.lighting, r.packaging)) for r in gs.itertuples()}
        missing = sorted(set(CONDITIONS.values()) - present)
        if missing:
            problems.append(f"series {s} lacks condition(s) {missing} "
                            "(A normal/none, B normal/transparent, C low/none, D low/transparent)")
    return problems


def matched_series_mask(m: pd.DataFrame) -> pd.Series:
    """Rows that belong to a complete matched A-D series of a known object."""
    sid = series_ids(m)
    ok = pd.Series(False, index=m.index)
    for s, idx in m[sid != ""].groupby(sid[sid != ""]).groups.items():
        g = m.loc[idx]
        conds = {CONDITIONS.get((r.lighting, r.packaging)) for r in g.itertuples()}
        if set(CONDITIONS.values()) <= conds and (g.object_id != UNKNOWN_OBJECT).all():
            ok.loc[idx] = True
    return ok


def object_grouping_valid(m: pd.DataFrame) -> bool:
    """Object-level bootstrap only when every photo has a known physical object."""
    return bool(len(m)) and (m.object_id.str.strip() != UNKNOWN_OBJECT).all() and m.object_id.nunique() >= 2


def check_path(file_path: str, true_label: str, root: Path) -> str | None:
    """Return a problem description, or None if the path is acceptable."""
    p = PurePosixPath(file_path)
    if p.is_absolute() or re.match(r"^[A-Za-z]:", file_path):
        return "absolute path not allowed"
    if ".." in p.parts:
        return "path traversal ('..') not allowed"
    if p.parts[:3] != PUBLIC_IMAGES.parts or len(p.parts) != 5:
        return f"must be {PUBLIC_IMAGES}/<class>/<file>.jpg"
    if p.parts[3] != true_label:
        return f"class folder '{p.parts[3]}' disagrees with true_label '{true_label}'"
    full = root / file_path
    images_dir = (root / str(PUBLIC_IMAGES)).resolve()
    if not full.exists():
        return "file is missing"
    if images_dir not in full.resolve().parents:            # symbolic link escaping the folder
        return "resolves outside data/test_public/images (symbolic link?)"
    return None


def check_image(full: Path) -> str | None:
    """The file must be a decodable JPEG that converts to RGB."""
    try:
        with Image.open(full) as img:
            fmt = img.format
            img.verify()                                    # structural check
        if fmt != "JPEG":
            return f"not a JPEG file (format {fmt})"
        with Image.open(full) as img:
            img.convert("RGB").load()                       # full decode
    except Exception as e:                                   # noqa: BLE001 - report any decode error
        return f"cannot decode image ({type(e).__name__})"
    return None


def unlisted_images(m: pd.DataFrame, root: Path) -> list[str]:
    """Image files inside data/test_public/images that the manifest does not list."""
    folder = root / str(PUBLIC_IMAGES)
    if not folder.exists():
        return []
    listed = set(m.file_path)
    found = [f.relative_to(root).as_posix() for f in folder.rglob("*")
             if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(set(found) - listed)


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------
def validate_manifest(m: pd.DataFrame, root: Path = ROOT, min_images: int = MIN_TEST_IMAGES,
                      known_hashes: set[str] | None = None, check_hashes: bool = True) -> list[str]:
    """All checks on an in-memory manifest. Returns the list of problems (empty = valid).

    check_hashes=False is used only by the freeze step, which computes the hashes itself.
    """
    problems = check_columns_and_values(m, min_images)
    if problems and problems[0].startswith("manifest lacks"):
        return problems
    problems += check_objects(m)
    for r in m.itertuples():
        issue = check_path(r.file_path, r.true_label, root)
        if issue:
            problems.append(f"{r.image_id}: {r.file_path}: {issue}")
            continue
        full = root / r.file_path
        issue = check_image(full)
        if issue:
            problems.append(f"{r.image_id}: {issue}")
        if check_hashes and sha256_file(full) != r.sha256:
            problems.append(f"{r.image_id}: SHA-256 differs from the manifest (file changed?)")
    extra = unlisted_images(m, root)
    if extra:
        problems.append(f"{len(extra)} image file(s) not listed in the manifest: {extra[:10]}")
    if known_hashes is None:
        known_hashes = train_val_hashes(root) if (root / "data/splits/dataset_manifest.csv").exists() else set()
    hashes = set(m.sha256) if check_hashes else {sha256_file(root / p) for p in m.file_path
                                                 if (root / p).exists()}
    overlap = hashes & known_hashes
    if overlap:
        problems.append(f"{len(overlap)} test photograph(s) identical to training/validation images")
    return problems


def summarize(m: pd.DataFrame, planned_objects_per_class: int = 10) -> dict:
    """Counts for an honest report (no problems, just facts)."""
    known = m[m.object_id != UNKNOWN_OBJECT]
    objects = known.groupby("true_label").object_id.nunique().reindex(CLASS_NAMES, fill_value=0)
    return {"n_images": int(len(m)),
            "images_with_unknown_object": int((m.object_id == UNKNOWN_OBJECT).sum()),
            "images_per_composition": ({str(k): int(v) for k, v in m.composition.value_counts().items()}
                                       if "composition" in m else {}),
            "images_in_matched_series": int(matched_series_mask(m).sum()),
            "images_per_class": m.true_label.value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict(),
            "objects_per_class": objects.to_dict(),
            "classes_below_object_plan": [c for c, n in objects.items() if n < planned_objects_per_class],
            "images_per_condition": {c: int(n) for c, n in pd.Series(
                [condition_of(a, b) for a, b in zip(m.lighting, m.packaging)]).value_counts().items()}}


def validate_frozen_test_set(root: Path = ROOT, min_images: int = MIN_TEST_IMAGES,
                             known_hashes: set[str] | None = None) -> dict:
    """Validate manifest + FREEZE.json + every photo. Raises TestSetError; returns a summary."""
    tdir = test_dir(root)
    manifest_path, freeze_path = tdir / "test_manifest.csv", tdir / "FREEZE.json"
    if not manifest_path.exists() or not freeze_path.exists():
        raise TestSetError(["smartphone test set is not frozen yet: data/test_public/"
                            "test_manifest.csv and FREEZE.json are required "
                            "(see docs/capture_protocol.md and docs/evaluation_protocol.md)"])
    try:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise TestSetError(["FREEZE.json is not valid JSON"])
    m = read_manifest(manifest_path)
    problems = []
    if sha256_file(manifest_path) != freeze.get("manifest_sha256"):
        problems.append("test_manifest.csv was modified after FREEZE.json was written")
    if freeze.get("n_images") != len(m):
        problems.append(f"manifest has {len(m)} rows, FREEZE.json says {freeze.get('n_images')}")
    problems += validate_manifest(m, root, min_images, known_hashes)
    if problems:
        raise TestSetError(problems)
    return {**summarize(m), "manifest_sha256": freeze["manifest_sha256"]}


def freeze_test_set(root: Path = ROOT, min_images: int = MIN_TEST_IMAGES,
                    known_hashes: set[str] | None = None) -> dict:
    """Fill sha256, validate EVERYTHING, and only then write manifest + FREEZE.json.

    On any problem nothing is written (the original manifest stays unchanged).
    """
    from src.utils import timestamp
    tdir = test_dir(root)
    manifest_path, freeze_path = tdir / "test_manifest.csv", tdir / "FREEZE.json"
    if freeze_path.exists():
        raise TestSetError(["FREEZE.json already exists: the test set is frozen and final"])
    if not manifest_path.exists():
        raise TestSetError(["data/test_public/test_manifest.csv not found"])
    m = read_manifest(manifest_path)
    if "sha256" not in m.columns:
        m["sha256"] = ""
    problems = validate_manifest(m, root, min_images, known_hashes, check_hashes=False)
    if problems:
        raise TestSetError(problems)
    m["sha256"] = [sha256_file(root / p) for p in m.file_path]
    if m.sha256.duplicated().any():                       # exact duplicate photographs
        dup = m.loc[m.sha256.duplicated(keep=False), "image_id"].tolist()
        raise TestSetError([f"identical image files: {dup}"])
    ordered = m[REQUIRED_COLUMNS + [c for c in m.columns if c not in REQUIRED_COLUMNS]]
    _atomic_write_text(manifest_path, ordered.to_csv(index=False))
    freeze = {"frozen_at": timestamp(), "n_images": len(m),
              "manifest_sha256": sha256_file(manifest_path), **summarize(m)}
    _atomic_write_text(freeze_path, json.dumps(freeze, indent=2))
    return freeze


def _atomic_write_text(path: Path, text: str) -> None:
    """Write to a temporary file, then rename: a crash never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

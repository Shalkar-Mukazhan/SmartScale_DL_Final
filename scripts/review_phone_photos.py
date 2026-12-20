"""Phase 10: provisional labels + private review page for the author's iPhone photographs.

    python scripts/review_phone_photos.py compile            # notes -> CSV tables + review.html
    python scripts/review_phone_photos.py import FILE.csv    # author's exported decisions -> human_confirmation.csv
    python scripts/review_phone_photos.py summary            # print the audit tables

Input: data/private/audit/notes/visual_notes_*.txt - one line per photograph, written during
the visual inspection of the contact sheets (AI suggestions, never final labels):
    id|category|classes|count|color|lighting|packaging|background|angle|confidence|flags|notes

Every AI field is prefixed `ai_`. Human fields are written ONLY by `import`, from a file the
author exported from review.html; a row is human-confirmed only if the author ticked it.
Nothing here runs a model, and nothing is written outside data/private/audit/.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                             # noqa: E402

from src.utils import CLASS_NAMES, ROOT                          # noqa: E402

NOTE_FIELDS = ["source_id", "ai_suggested_label", "ai_product_classes", "ai_object_count", "ai_color",
               "ai_suggested_lighting", "ai_suggested_packaging", "ai_background", "ai_angle",
               "ai_review_confidence", "ai_flags", "ai_notes"]
CATEGORIES = CLASS_NAMES + ["multiple_same_class", "mixed_products", "uncertain", "unrelated", "technical_issue"]
CONDITION = {("normal", "none"): "A", ("normal", "transparent"): "B",
             ("low", "none"): "C", ("low", "transparent"): "D"}
PRIVACY_FLAGS = {"private_document"}
ALTERED_FLAGS = {"cut", "bitten", "peeled"}                     # not a product as sold at a scale
HUMAN_FIELDS = ["human_label", "human_lighting", "human_packaging", "human_object_id", "human_series_id",
                "human_dataset", "human_reshoot", "human_notes", "human_confirmed", "human_confirmed_at"]
HUMAN_DATASETS = {"", "primary", "mixed_products", "exclude"}
# Same physical object: only pairs/sets with visible evidence (sequence seconds apart + same
# marks). Everything else stays unassigned for the author.
OBJECT_EVIDENCE = [
    ("cand_apple_yellow_spotted", ["P5740", "P5741"], "medium", "same spots and stem, 14 s apart"),
    ("cand_apple_red_01", ["P5744", "P5745"], "medium", "same colour pattern, 8 s apart"),
    ("cand_apple_green_01", ["P5783", "P5784"], "medium", "same apple in hand, 13 s apart"),
    ("cand_apple_darkred_bruised", ["P5788", "P5789", "P5790", "P5793", "P5794", "P5795"], "medium",
     "dark-red apple with the same bruise near the stem; later bitten"),
    ("cand_orange_sticker", ["P5841", "P5843", "P5844"], "medium", "same brand sticker and shape"),
    ("cand_orange_peeled", ["P5845", "P5846"], "medium", "same partly peeled orange"),
    ("cand_banana_sticker", ["P5857", "P5859", "P5865", "P5873", "P5876"], "uncertain",
     "banana with the same brand sticker; could be different bananas of one bunch"),
    ("cand_banana_dark_lid", ["P5863", "P5864"], "high", "same setup 3 s apart"),
    ("cand_banana_bag_01", ["P5869", "P5870"], "high", "same setup 2 s apart"),
]


def audit_dir(root: Path = ROOT) -> Path:
    return root / "data" / "private" / "audit"


# ----------------------------------------------------------------------------- notes -> table
def read_notes(notes_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(notes_dir.glob("visual_notes_*.txt")):
        for line in f.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) != len(NOTE_FIELDS):
                raise ValueError(f"{f.name}: expected {len(NOTE_FIELDS)} fields: {line[:60]}")
            row = dict(zip(NOTE_FIELDS, parts))
            row["visually_inspected_sheet"] = f.stem.replace("visual_notes_", "")
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.source_id.duplicated().any():
        raise ValueError(f"duplicate notes for {df.source_id[df.source_id.duplicated()].tolist()}")
    bad = set(df.ai_suggested_label) - set(CATEGORIES)
    if bad:
        raise ValueError(f"unknown categories {bad}")
    return df


def flags(row) -> set[str]:
    return {f for f in str(row.ai_flags).split(";") if f}


def proposed_dataset(row) -> str:
    """Primary / stress / review proposal from the visual notes (provisional).

    Revised design (2026-12-20): one OR several instances of one class = primary candidate
    (composition single_instance / multiple_same_class); unknown lighting and other packaging
    stay in the overall evaluation. Mixed classes = separate stress test.
    """
    fl = flags(row)
    if row.ai_suggested_label in ("uncertain", "technical_issue", "unrelated"):
        return "review_required"
    if fl & PRIVACY_FLAGS:
        return "review_required"
    if row.ai_suggested_label == "mixed_products":
        return "stress_mixed_products"
    if fl & ALTERED_FLAGS or row.ai_review_confidence == "uncertain":
        return "review_required"
    return "primary_candidate"


def composition(row) -> str:
    if row.ai_suggested_label == "multiple_same_class":
        return "multiple_same_class"
    return "single_instance" if row.ai_suggested_label in CLASS_NAMES else ""


def primary_class(row) -> str:
    if row.ai_suggested_label in CLASS_NAMES:
        return row.ai_suggested_label
    if row.ai_suggested_label == "multiple_same_class" and row.ai_product_classes in CLASS_NAMES:
        return row.ai_product_classes
    return ""


def review_reasons(row) -> str:
    fl, r = flags(row), []
    if fl & PRIVACY_FLAGS:
        r.append("printed personal document visible")
    if fl & ALTERED_FLAGS:
        r.append("product cut/bitten/peeled")
    if "very_dark" in fl:
        r.append("product barely visible")
    if "blur" in fl:
        r.append("blur")
    if row.ai_review_confidence == "uncertain":
        r.append("AI visual review uncertain")
    if row.ai_suggested_label in ("uncertain", "technical_issue"):
        r.append(f"label {row.ai_suggested_label}")
    if row.ai_suggested_lighting == "uncertain":
        r.append("lighting unclear - author knows the real condition")
    if row.ai_suggested_packaging == "other":
        r.append("plastic container (not the planned bag)")
    if "label_sticker" in fl:
        r.append("sticker/label may reveal the product")
    return "; ".join(r)


def series_candidates(df: pd.DataFrame) -> pd.Series:
    """Contiguous capture runs of one class + one condition = one photographic setup."""
    out, prev, n = [], None, {}
    for r in df.itertuples():
        cond = CONDITION.get((r.ai_suggested_lighting, r.ai_suggested_packaging), "X")
        key = (r.ai_suggested_label, cond)
        if r.ai_suggested_label not in CLASS_NAMES:
            out.append("")
            prev = None
            continue
        if key != prev:
            n[key] = n.get(key, 0) + 1
        out.append(f"{r.ai_suggested_label}_{cond}_run{n[key]:02d}")
        prev = key
    return pd.Series(out, index=df.index)


def compile_tables(root: Path = ROOT) -> pd.DataFrame:
    out = audit_dir(root)
    inv = pd.read_csv(out / "original_inventory.csv", dtype={"source_id": str})
    tech = pd.read_csv(out / "technical_audit.csv", dtype={"source_id": str})
    notes = read_notes(out / "notes")
    missing = set(inv.source_id) - set(notes.source_id)
    if missing:
        raise ValueError(f"{len(missing)} photographs have no visual notes: {sorted(missing)[:10]}")
    df = inv[["source_id", "capture_order", "original_filename", "width", "height", "capture_datetime"]] \
        .merge(notes, on="source_id").sort_values("capture_order").reset_index(drop=True)
    df["ai_suggested_condition"] = [CONDITION.get((a, b), "uncertain")
                                    for a, b in zip(df.ai_suggested_lighting, df.ai_suggested_packaging)]
    df["ai_series_candidate"] = series_candidates(df)
    obj = {i: (oid, conf) for oid, ids, conf, _ in OBJECT_EVIDENCE for i in ids}
    df["ai_object_candidate"] = [obj.get(i, ("", ""))[0] for i in df.source_id]
    df["ai_object_confidence"] = [obj.get(i, ("", "unassigned"))[1] or "unassigned" for i in df.source_id]
    df["ai_proposed_dataset"] = [proposed_dataset(r) for r in df.itertuples()]
    df["ai_composition"] = [composition(r) for r in df.itertuples()]
    df["ai_primary_class"] = [primary_class(r) for r in df.itertuples()]
    df["review_reasons"] = [review_reasons(r) for r in df.itertuples()]
    df["visual_review_status"] = "inspected_on_contact_sheet"
    enlarged = df.ai_notes.str.contains("enlarged", regex=False)
    df.loc[enlarged, "visual_review_status"] = "inspected_on_contact_sheet_and_enlarged"
    df["human_confirmed"] = False                                  # never set here

    df.to_csv(out / "visual_review.csv", index=False)
    cols = ["source_id", "capture_order", "ai_suggested_label", "ai_product_classes", "ai_object_count",
            "ai_suggested_lighting", "ai_suggested_packaging", "ai_suggested_condition", "ai_background",
            "ai_angle", "ai_series_candidate", "ai_object_candidate", "ai_object_confidence",
            "ai_review_confidence", "ai_proposed_dataset", "ai_composition", "ai_primary_class",
            "review_reasons", "human_confirmed"]
    df[cols].to_csv(out / "proposed_labels.csv", index=False)

    priv = df[df.ai_flags.str.contains("private_document|person_partial|label_sticker|device|background_items")]
    priv = priv.assign(privacy_issue=[
        "; ".join(x for x in ["personal document text readable" if "private_document" in f else "",
                              "part of a person (no face)" if "person_partial" in f else "",
                              "product/store sticker (possible label shortcut)" if "label_sticker" in f else "",
                              "laptop / device brand visible" if "device" in f else "",
                              "room items in background" if "background_items" in f else ""] if x)
        for f in priv.ai_flags])
    priv["recommended_action"] = ["exclude from public set or re-shoot (document readable)"
                                  if "private_document" in f else
                                  "keep; author decides (sticker = mild shortcut risk)" if "label_sticker" in f else
                                  "keep (no personal information)" for f in priv.ai_flags]
    priv[["source_id", "privacy_issue", "recommended_action"]].to_csv(out / "privacy_review.csv", index=False)

    groups = pd.DataFrame([{"object_candidate": oid, "image_ids": " ".join(ids), "n": len(ids),
                            "confidence": conf, "evidence": ev} for oid, ids, conf, ev in OBJECT_EVIDENCE])
    groups.to_csv(out / "object_group_candidates.csv", index=False)

    tech_flags = tech.merge(df[["source_id", "ai_flags", "ai_suggested_lighting"]], on="source_id")
    tech_flags["technical_class"] = [
        "unusable_or_product_invisible" if "very_dark" in f and lab == "technical_issue" else
        "potential_technical_problem" if ("very_dark" in f or "blur" in f) else
        "valid_challenging_example" if light == "low" else "ok"
        for f, light, lab in zip(tech_flags.ai_flags, tech_flags.ai_suggested_lighting,
                                 df.set_index("source_id").loc[tech_flags.source_id].ai_suggested_label)]
    tech_flags.drop(columns=["ai_flags", "ai_suggested_lighting"]).to_csv(out / "technical_audit.csv", index=False)

    hc = out / "human_confirmation.csv"
    if not hc.exists():                                            # empty template, nothing confirmed
        tpl = df[["source_id"]].copy()
        for c in HUMAN_FIELDS:
            tpl[c] = False if c == "human_confirmed" else ""
        tpl.to_csv(hc, index=False)
    if not (out / "review.html").exists():         # the first review page is preserved as it was
        write_html(df, out)
    category_sheets(df, out)
    return df


def category_sheets(df: pd.DataFrame, out: Path) -> None:
    """Contact sheets per proposed group, for checking in Finder/Preview without the browser."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audit_phone_photos import write_sheets
    inv = pd.read_csv(out / "original_inventory.csv", dtype={"source_id": str})
    dup = pd.read_csv(out / "duplicate_candidates.csv", dtype=str)
    groups = {c: df.ai_proposed_dataset.str.startswith("primary") & (df.ai_suggested_label == c) for c in CLASS_NAMES}
    groups = {c: df.ai_proposed_dataset.str.startswith("primary") & (df.ai_primary_class == c) for c in CLASS_NAMES}
    groups.update({"same_class_groups": df.ai_proposed_dataset.str.startswith("primary")
                   & (df.ai_composition == "multiple_same_class"),
                   "mixed_products": df.ai_proposed_dataset == "stress_mixed_products",
                   "uncertain": df.ai_suggested_label.isin(["uncertain"]) | (df.ai_review_confidence == "uncertain"),
                   "technical_issues": df.ai_flags.str.contains("very_dark|blur"),
                   "privacy_review": df.ai_flags.str.contains("private_document|person_partial"),
                   "duplicate_review": df.source_id.isin(set(dup.image_a) | set(dup.image_b))})
    for name, sel in groups.items():
        d = out / "contact_sheets" / name
        for old in d.glob(f"{name}_*.jpg"):
            old.unlink()
        ids = set(df.source_id[sel])
        if ids:
            write_sheets(inv[inv.source_id.isin(ids)], d, out / "thumbs", name, name.upper())


# ----------------------------------------------------------------------------- review page
def write_html(df: pd.DataFrame, out: Path) -> None:
    items = []
    for r in df.itertuples():
        items.append({k: (v if isinstance(v, (int, float, bool)) else str(v)) for k, v in r._asdict().items()
                      if k != "Index"})
    data = json.dumps(items, ensure_ascii=False)
    page = (Path(__file__).with_name("review_template.html").read_text()
            .replace("/*DATA*/[]", data)
            .replace("{{CLASSES}}", json.dumps(CLASS_NAMES))
            .replace("{{GENERATED}}", html.escape(datetime.now().strftime("%Y-%m-%d %H:%M"))))
    (out / "review.html").write_text(page, encoding="utf-8")


# ----------------------------------------------------------------------------- import decisions
COMPOSITION_TAG = {"[composition=one]": "single_instance", "[composition=group]": "multiple_same_class"}
DATASET_ALIASES = {"same_class_group": "primary"}       # v1 page; composition comes from the label


def parse_composition(notes: str, label: str) -> tuple[str, str]:
    """review_v2.html writes '[composition=one|group] ' at the start of human_notes."""
    n = (notes or "").strip()
    for tag, comp in COMPOSITION_TAG.items():
        if n.startswith(tag):
            return comp, n[len(tag):].strip()
    return ("multiple_same_class" if label == "multiple_same_class" else ""), n


def import_decisions(path: Path, root: Path = ROOT) -> pd.DataFrame:
    """Read the author's export (review.html v1 or review_v2.html) -> human_confirmation.csv.

    Only rows the author ticked are confirmed; nothing is confirmed here. Blank lighting /
    packaging of a confirmed row means the author does not know it -> 'unknown'.
    """
    out = audit_dir(root)
    vr_path = out / "visual_review.csv"
    known = set(pd.read_csv(out / "original_inventory.csv", dtype=str).source_id)
    private = set()
    if vr_path.exists():
        vr = pd.read_csv(vr_path, dtype=str, keep_default_na=False)
        private = set(vr.source_id[vr.ai_flags.str.contains("private_document")])
    dec = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ["source_id"] + HUMAN_FIELDS if c not in dec.columns]
    if missing:
        raise ValueError(f"exported file lacks columns {missing}")
    unknown = set(dec.source_id) - known
    if unknown:
        raise ValueError(f"unknown image ids {sorted(unknown)[:5]}")
    if dec.source_id.duplicated().any():
        raise ValueError(f"duplicate rows for {dec.source_id[dec.source_id.duplicated()].tolist()[:5]}")
    dec["human_confirmed"] = dec.human_confirmed.str.strip().str.lower().eq("true")
    dec["human_dataset"] = dec.human_dataset.replace(DATASET_ALIASES)
    comp_notes = [parse_composition(n, l) for n, l in zip(dec.human_notes, dec.human_label)]
    dec["human_composition"] = [c for c, _ in comp_notes]
    dec["human_notes"] = [n for _, n in comp_notes]
    dec.loc[dec.human_label == "multiple_same_class", "human_label"] = ""     # v1 group label: class needed
    problems = []
    for r in dec.itertuples():
        tag = r.source_id
        if r.human_label and r.human_label not in CATEGORIES:
            problems.append(f"{tag}: label {r.human_label}")
        if r.human_lighting not in ("", "normal", "low", "unknown"):
            problems.append(f"{tag}: lighting {r.human_lighting}")
        if r.human_packaging not in ("", "none", "transparent", "other", "unknown"):
            problems.append(f"{tag}: packaging {r.human_packaging}")
        if r.human_dataset not in HUMAN_DATASETS:
            problems.append(f"{tag}: dataset {r.human_dataset}")
        if not r.human_confirmed:
            continue
        if r.human_dataset == "primary":
            if r.human_label not in CLASS_NAMES:
                problems.append(f"{tag}: a primary photo needs one of the five classes")
            if not r.human_composition:
                problems.append(f"{tag}: a primary photo needs composition (one / group)")
            if tag in private:
                problems.append(f"{tag}: readable private document - cannot be in the public set")
        elif not r.human_dataset:
            problems.append(f"{tag}: confirmed without a dataset decision")
    if problems:
        raise ValueError("invalid decisions:\n  " + "\n  ".join(problems[:20]))
    conf = dec.human_confirmed
    for col in ("human_lighting", "human_packaging"):
        dec.loc[conf & (dec[col] == ""), col] = "unknown"
    dec = dec[["source_id"] + HUMAN_FIELDS + ["human_composition"]]
    dec.to_csv(out / "human_confirmation.csv", index=False)
    return dec


# ----------------------------------------------------------------------------- public export
def export_public(root: Path = ROOT, min_images: int = 200, known_hashes: set[str] | None = None) -> pd.DataFrame:
    """Confirmed primary photos -> data/test_public (no EXIF/GPS), mixed -> data/stress_test.

    Refuses: unconfirmed rows, private-document photos, identical originals, a frozen set,
    an existing export. The link to the original file names stays private.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_phone_test import metadata_problems, to_public_jpeg
    from src.testset import TestSetError, condition_of, validate_manifest
    out = audit_dir(root)
    test_dir, stress_dir = root / "data/test_public", root / "data/stress_test"
    if (test_dir / "FREEZE.json").exists():
        raise SystemExit("data/test_public is FROZEN: export refused")
    if (test_dir / "test_manifest.csv").exists() or any((test_dir / "images").rglob("*.jpg")):
        raise SystemExit("an export already exists in data/test_public; archive it first")
    inv = pd.read_csv(out / "original_inventory.csv", dtype=str, keep_default_na=False).set_index("source_id")
    vr = pd.read_csv(out / "visual_review.csv", dtype=str, keep_default_na=False).set_index("source_id")
    hc = pd.read_csv(out / "human_confirmation.csv", dtype=str, keep_default_na=False)
    hc = hc[hc.human_confirmed.str.lower() == "true"]
    prim = hc[hc.human_dataset == "primary"].copy()
    problems = [f"{i}: private document" for i in prim.source_id if "private_document" in vr.loc[i, "ai_flags"]]
    shas = inv.loc[prim.source_id, "sha256"]
    if shas.duplicated().any():
        problems.append(f"identical originals: {shas[shas.duplicated()].index.tolist()}")
    if len(prim) < min_images:
        problems.append(f"only {len(prim)} confirmed primary photographs; at least {min_images} required")
    if problems:
        raise TestSetError(problems)
    rows, mapping, counter = [], [], {}
    for r in prim.sort_values("source_id").itertuples():
        counter[r.human_label] = counter.get(r.human_label, 0) + 1
        image_id = f"{r.human_label}_{counter[r.human_label]:03d}"
        rel = f"data/test_public/images/{r.human_label}/{image_id}.jpg"
        to_public_jpeg(root / inv.loc[r.source_id, "relative_source_path"], root / rel)
        issues = metadata_problems(root / rel)
        if issues:
            raise TestSetError([f"{image_id}: metadata check failed: {issues}"])
        rows.append({"image_id": image_id, "file_path": rel, "true_label": r.human_label,
                     "object_id": r.human_object_id or "unknown", "series_id": r.human_series_id,
                     "lighting": r.human_lighting or "unknown", "packaging": r.human_packaging or "unknown",
                     "background": vr.loc[r.source_id, "ai_background"] or "unknown",
                     "angle": vr.loc[r.source_id, "ai_angle"] or "unknown",
                     "composition": r.human_composition, "human_confirmed": "true",
                     "sha256": sha256_of(root / rel),
                     "condition": condition_of(r.human_lighting, r.human_packaging)})
        mapping.append({"image_id": image_id, "source_id": r.source_id})
    m = pd.DataFrame(rows)
    test_dir.mkdir(parents=True, exist_ok=True)
    m.to_csv(test_dir / "test_manifest.csv", index=False)
    mixed = hc[hc.human_dataset == "mixed_products"]
    srows, sproblems = [], []
    for r in mixed.sort_values("source_id").itertuples():
        if "private_document" in vr.loc[r.source_id, "ai_flags"]:
            continue
        labels = mixed_labels(r.human_notes)
        if len(labels) < 2:
            sproblems.append(f"{r.source_id}: mixed photo needs 2+ classes in the note (e.g. apple+tomato)")
            continue
        image_id = f"mixed_{len(srows) + 1:02d}"
        rel = f"data/stress_test/images/{image_id}.jpg"
        to_public_jpeg(root / inv.loc[r.source_id, "relative_source_path"], root / rel)
        issues = metadata_problems(root / rel)
        if issues:
            raise TestSetError([f"{image_id}: metadata check failed: {issues}"])
        srows.append({"image_id": image_id, "file_path": rel, "true_labels": ";".join(labels),
                      "n_products": len(labels), "lighting": r.human_lighting or "unknown",
                      "packaging": r.human_packaging or "unknown",
                      "background": vr.loc[r.source_id, "ai_background"] or "unknown",
                      "angle": vr.loc[r.source_id, "ai_angle"] or "unknown",
                      "sha256": sha256_of(root / rel)})
        mapping.append({"image_id": image_id, "source_id": r.source_id})
    if sproblems:
        print("mixed photos skipped:\n  - " + "\n  - ".join(sproblems))
    pd.DataFrame(mapping).to_csv(out / "public_mapping.csv", index=False)          # PRIVATE
    if srows:
        stress_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(srows).to_csv(stress_dir / "stress_manifest.csv", index=False)
    remaining = validate_manifest(m, root, min_images, known_hashes)
    print(f"exported {len(m)} primary + {len(srows)} mixed photographs (not frozen)")
    print("validation PASSED" if not remaining else "validation problems:\n  - " + "\n  - ".join(remaining))
    return m


def mixed_labels(notes: str) -> list[str]:
    """Classes named in the author's note of a mixed photo, e.g. 'apple + tomato' -> [apple, tomato]."""
    text = (notes or "").lower()
    stems = {"apple": ["apple", "яблок"], "banana": ["banana", "банан"], "orange": ["orange", "апельсин"],
             "tomato": ["tomato", "помидор", "томат"], "cucumber": ["cucumber", "огур"]}
    return sorted(c for c in CLASS_NAMES if any(w in text for w in stems[c]))


def sha256_of(p: Path) -> str:
    from src.utils import sha256_file
    return sha256_file(p)


# ----------------------------------------------------------------------------- summary tables
def summary_tables(root: Path = ROOT) -> dict[str, pd.DataFrame]:
    out = audit_dir(root)
    inv = pd.read_csv(out / "original_inventory.csv", dtype={"source_id": str})
    vr = pd.read_csv(out / "visual_review.csv", dtype={"source_id": str}, keep_default_na=False)
    dup = pd.read_csv(out / "duplicate_candidates.csv")
    t1 = pd.DataFrame({"item": ["Total files", "Photographs", "HEIC", "JPEG", "Other formats", "Decodable",
                                "Corrupted", "Exact duplicates", "Near-duplicate pairs (pHash<=6)",
                                "With EXIF", "With GPS metadata"],
                       "count": [len(inv), (inv.file_kind == "photo").sum(), inv.extension.str.lower().isin(["heic", "heif"]).sum(),
                                 inv.extension.str.lower().isin(["jpg", "jpeg"]).sum(),
                                 (~inv.extension.str.lower().isin(["heic", "heif", "jpg", "jpeg"])).sum(),
                                 (inv.decode_status == "ok").sum(), (inv.decode_status != "ok").sum(),
                                 (inv.exact_duplicate_of.astype(str).replace("nan", "") != "").sum(), len(dup),
                                 inv.has_exif.sum(), inv.has_gps.sum()]})
    prim = vr[vr.ai_proposed_dataset == "primary_candidate"]
    t2 = pd.crosstab(prim.ai_primary_class, prim.ai_suggested_condition).reindex(index=CLASS_NAMES, fill_value=0)
    for c in ["A", "B", "C", "D", "uncertain"]:
        if c not in t2.columns:
            t2[c] = 0
    t2 = t2[["A", "B", "C", "D", "uncertain"]]
    t2["Total"] = t2.sum(axis=1)
    comp = pd.crosstab(prim.ai_primary_class, prim.ai_composition).reindex(index=CLASS_NAMES, fill_value=0)
    t2 = t2.join(comp)
    t2.loc["Total"] = t2.sum()
    t3 = pd.DataFrame({"lighting": prim.ai_suggested_lighting.value_counts(),
                       "packaging": prim.ai_suggested_packaging.value_counts()}).fillna(0).astype(int)
    stress = vr[vr.ai_proposed_dataset.str.startswith("stress")]
    t4 = stress.groupby(["ai_proposed_dataset", "ai_product_classes"]).agg(
        photos=("source_id", "size"),
        no_bag=("ai_suggested_packaging", lambda s: (s == "none").sum()),
        bag=("ai_suggested_packaging", lambda s: (s == "transparent").sum()),
        container=("ai_suggested_packaging", lambda s: (s == "other").sum()),
        normal=("ai_suggested_lighting", lambda s: (s == "normal").sum()),
        low=("ai_suggested_lighting", lambda s: (s == "low").sum()))
    rev = vr[vr.ai_proposed_dataset == "review_required"]
    return {"t1": t1, "t2": t2, "t3_light_pack": t3, "t4": t4, "review": rev[["source_id", "ai_suggested_label", "review_reasons"]]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compile", "import", "summary", "export"])
    ap.add_argument("file", nargs="?")
    a = ap.parse_args()
    if a.step == "compile":
        df = compile_tables()
        print(f"{len(df)} photographs -> visual_review.csv, proposed_labels.csv, review.html "
              f"(human-confirmed: 0 - only the author confirms)")
    elif a.step == "import":
        if not a.file:
            raise SystemExit("give the exported CSV: python scripts/review_phone_photos.py import ~/Downloads/....csv")
        d = import_decisions(Path(a.file).expanduser())
        print(f"imported {len(d)} rows, human-confirmed: {int(d.human_confirmed.sum())}")
    elif a.step == "export":
        export_public()
    else:
        tables = summary_tables()
        rows = []
        for name, t in tables.items():
            print(f"\n== {name} ==\n{t.to_string()}")
            flat = t.reset_index() if name in ("t2", "t3_light_pack", "t4") else t
            rows.append(flat.assign(table=name))
        pd.concat(rows, ignore_index=True).to_csv(audit_dir() / "dataset_summary.csv", index=False)
        print("\n(provisional: AI visual suggestions, not confirmed by the author)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

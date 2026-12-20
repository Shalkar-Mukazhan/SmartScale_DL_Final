"""Append-only log of visual review decisions (Phase 4, QC rubric v2).

Every decision is ONE row (an "event") in data/splits/review_history.csv.
Nothing is ever overwritten: the current status of an image is simply its
latest event (highest event_id). This keeps the full history of changed
decisions, e.g. ACCEPT (round R1, rubric v1) -> REJECT (round R4, rubric v2).

Review rounds
  R1_ai_v1                  Claude, contact sheets, rubric v1 (imported from
                            review/visual_review_claude_ai.csv, Phase 3B)
  R2_chatgpt_second_review  ChatGPT second opinion on the 71 REVIEW images,
                            obtained by the author (AI-assisted, NOT human)
  R3_ai_detail_recheck      Claude, one image at a time (photo + crop)
  R4_ai_accept_recheck_v2   Claude re-inspects every earlier ACCEPT (rubric v2)
  R5_ai_pool_v2             Claude reviews the UNREVIEWED pool (rubric v2)

Sub-commands
  init           create review_history.csv from the R1 file (only once)
  second-review  map (sheet PNG, local index) -> ImageID and log R2
  sheets         make large-tile review sheets (pool / accept / recheck)
  record         log the decisions for one viewed sheet
  status         counts per class and status
"""
from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from common import ROOT, load_config, p
from quality_control import REASONS, STATUSES, load_oriented, pixel_box
from sheets import render_detail, render_grid

COLS = ["event_id", "image_id", "original_class", "previous_status", "updated_status",
        "reason", "confused_with", "review_method", "review_round", "reviewer",
        "rubric_version", "sheet_id", "position", "review_date", "notes"]
ROUND_ORDER = ["R1_ai_v1", "R2_chatgpt_second_review", "R3_ai_detail_recheck",
               "R4_ai_accept_recheck_v2", "R5_ai_pool_v2"]


def hist_path(cfg):
    return p(cfg, "splits") / "review_history.csv"


def load_history(cfg) -> pd.DataFrame:
    h = pd.read_csv(hist_path(cfg), dtype=str, keep_default_na=False)
    h["event_id"] = h.event_id.astype(int)
    return h


def current_status(cfg) -> pd.DataFrame:
    """Latest event per image = current visual decision."""
    h = load_history(cfg).sort_values("event_id")
    return h.drop_duplicates("image_id", keep="last").set_index("image_id")


def append_events(cfg, rows: list[dict]) -> None:
    h = load_history(cfg)
    cur = h.sort_values("event_id").drop_duplicates("image_id", keep="last") \
           .set_index("image_id").updated_status
    start = int(h.event_id.max()) + 1 if len(h) else 1
    new = pd.DataFrame(rows)
    new["previous_status"] = new.image_id.map(cur).fillna("UNREVIEWED")
    new["event_id"] = range(start, start + len(new))
    new["review_date"] = date.today().isoformat()
    for c in COLS:
        if c not in new:
            new[c] = ""
    pd.concat([h, new[COLS]], ignore_index=True).to_csv(hist_path(cfg), index=False)


# ---------------------------------------------------------------------------
def cmd_init(cfg) -> None:
    assert not hist_path(cfg).exists(), "review_history.csv exists already"
    r1 = pd.read_csv(p(cfg, "splits") / "review" / "visual_review_claude_ai.csv",
                     dtype=str, keep_default_na=False)
    h = pd.DataFrame({
        "event_id": range(1, len(r1) + 1), "image_id": r1.image_id,
        "original_class": r1.class_name, "previous_status": "UNREVIEWED",
        "updated_status": r1.visual_status, "reason": r1.rejection_reason,
        "confused_with": "", "review_method": r1.review_method, "review_round": "R1_ai_v1",
        "reviewer": r1.reviewer, "rubric_version": "1.0", "sheet_id": r1.sheet_id,
        "position": r1.position, "review_date": r1.review_date, "notes": r1.notes})
    h.to_csv(hist_path(cfg), index=False)
    print("imported", len(h), "R1 events:", h.updated_status.value_counts().to_dict())


def cmd_second_review(cfg, input_csv: str) -> None:
    """Apply the ChatGPT second review. Numbers are LOCAL to each sheet PNG, so the
    mapping uses (sheet_id, position) -> image_id from sheet_index.csv."""
    inp = pd.read_csv(ROOT / input_csv, dtype=str, keep_default_na=False)
    inp["sheet_id"] = inp.sheet_png.str.replace(".png", "", regex=False)
    inp["position"] = inp.local_index.astype(int)
    idx = pd.read_csv(p(cfg, "splits") / "review" / "sheet_index.csv")
    m = inp.merge(idx, on=["sheet_id", "position"], how="left", validate="one_to_one")
    assert m.image_id.notna().all(), m[m.image_id.isna()]
    # every PNG must contain exactly the positions given (no gaps, no extras)
    for s, g in idx[idx.sheet_id.isin(inp.sheet_id)].groupby("sheet_id"):
        assert set(g.position) == set(m[m.sheet_id == s].position), f"position mismatch {s}"
    cur = current_status(cfg)
    assert (m.image_id.map(cur.updated_status) == "REVIEW").all(), "item not REVIEW before R2"
    # duplicates: same image shown twice must get the same decision
    per_img = m.groupby("image_id").agg(n=("position", "size"), dec=("decision", "nunique"),
                                        shown=("sheet_id", lambda s: list(s)))
    dups = per_img[per_img.n > 1]
    print(f"displayed positions: {len(m)}, unique ImageIDs: {m.image_id.nunique()}")
    print("images displayed twice:\n", dups.to_string())
    assert (dups.dec == 1).all(), "conflicting decisions for a duplicate display"
    u = m.drop_duplicates("image_id", keep="first")
    print("unique decisions:", u.decision.value_counts().to_dict())
    rows = []
    for r in u.itertuples():
        excl = r.decision == "EXCLUDE"
        assert not excl or r.reason_code in REASONS, r.reason_code
        also = per_img.loc[r.image_id, "shown"]
        rows.append({"image_id": r.image_id, "original_class": r.class_name,
                     "updated_status": "REJECT" if excl else "REVIEW",
                     "reason": r.reason_code if excl else "",
                     "confused_with": r.confused_with,
                     "review_method": "ai_second_opinion_contact_sheet",
                     "review_round": "R2_chatgpt_second_review",
                     "reviewer": "chatgpt_ai_via_author", "rubric_version": "2.0",
                     "sheet_id": r.sheet_id, "position": r.position,
                     "notes": ("EXCLUDE" if excl else "RECHECK") +
                              (f"; shown on {also}" if len(also) > 1 else "") +
                              ("; reason code assigned by claude_ai" if excl else "") +
                              (f"; {r.note}" if r.note else "")})
    append_events(cfg, rows)


# ---------------------------------------------------------------------------
def tile_items(df: pd.DataFrame) -> list[dict]:
    out = []
    for i, r in enumerate(df.itertuples(), 1):
        flags = "".join(f for f, v in (("O", r.is_occluded), ("T", r.is_truncated),
                                       ("G", r.is_group_of)) if v == 1)
        out.append({"crop": ROOT / r.crop_path,
                    "label1": f"#{i} {r.image_id[:8]} {int(r.crop_width)}x{int(r.crop_height)} {flags}",
                    "label2": str(r.title) if pd.notna(r.title) else ""})
    return out


def pool_frame(cfg) -> pd.DataFrame:
    """Candidates + technical QC (only technically valid images can be viewed)."""
    cand = pd.read_csv(p(cfg, "splits") / "candidates.csv")
    qc = pd.read_csv(p(cfg, "splits") / "technical_qc.csv")[
        ["image_id", "technical_status", "crop_path", "crop_width", "crop_height"]]
    return cand.merge(qc, on="image_id")


def cmd_sheets(cfg, source: str, class_name: str, first: int, last: int,
               per_sheet: int, cols: int, tile: int, ids: str = "") -> None:
    df = pool_frame(cfg)
    if source == "ids":         # detail pages for images marked REVIEW on a grid sheet
        want = [i.strip() for i in ids.split(",") if i.strip()]
        sel = df[df.image_id.isin(want)]
        assert len(sel) == len(want), set(want) - set(sel.image_id)
        return detail_pages(cfg, sel)
    df = df[(df.technical_status == "PASS") & (df.class_name == class_name)]
    h = load_history(cfg)
    if source == "pool":        # frozen random order (seed 42) from review_queue.csv
        q = pd.read_csv(p(cfg, "splits") / "review" / "review_queue.csv")[["image_id", "review_order"]]
        df = df.merge(q, on="image_id").sort_values("review_order")
        prefix = f"pool_v2_{class_name}"
    elif source == "accept":    # every image that was ACCEPT after round R1
        acc = set(h[(h.review_round == "R1_ai_v1") & (h.updated_status == "ACCEPT")].image_id)
        df = df[df.image_id.isin(acc)].sort_values("image_id")
        prefix = f"accept_recheck_{class_name}"
    elif source == "recheck":   # RECHECK images of round R2: one detail page each
        rc = h[(h.review_round == "R2_chatgpt_second_review") & (h.updated_status == "REVIEW")]
        df = df[df.image_id.isin(rc.image_id)].sort_values("image_id")
        return detail_pages(cfg, df)
    out_dir = p(cfg, "figures") / "contact_sheets" / prefix
    idx_rows = []
    for s in range(first, last + 1):
        chunk = df.iloc[(s - 1) * per_sheet: s * per_sheet]
        if chunk.empty:
            break
        sid = f"{prefix}_{s:03d}"
        render_grid(tile_items(chunk), out_dir / f"{sid}.png",
                    f"{sid}   labelled class: {class_name}   (title = Flickr photo title)",
                    cols=cols, tile=tile)
        idx_rows += [{"sheet_id": sid, "position": i, "image_id": iid, "class_name": class_name}
                     for i, iid in enumerate(chunk.image_id, 1)]
        print(sid, len(chunk))
    save_index(cfg, idx_rows)
    print(f"{class_name}: {len(df)} images in this source = {-(-len(df) // per_sheet)} sheets")


def detail_pages(cfg, df: pd.DataFrame) -> None:
    out_dir = p(cfg, "figures") / "contact_sheets" / "detail_recheck"
    idx_rows = []
    for r in df.itertuples():
        photo = load_oriented(p(cfg, "oi_images") / f"{r.image_id}.jpg", r.rotation,
                              cfg["orientation"]["rule"])
        box = pixel_box(r, *photo.size)
        sid = f"detail_{r.image_id}"
        render_detail(photo, box, ROOT / r.crop_path, out_dir / f"{sid}.png",
                      f"{r.image_id} [{r.class_name}] crop {int(r.crop_width)}x{int(r.crop_height)}"
                      f"  title: {r.title}")
        idx_rows.append({"sheet_id": sid, "position": 1, "image_id": r.image_id,
                         "class_name": r.class_name})
    save_index(cfg, idx_rows)
    print(len(idx_rows), "detail pages ->", out_dir.relative_to(ROOT))


def save_index(cfg, rows: list[dict]) -> None:
    path = p(cfg, "splits") / "review" / "sheet_index.csv"
    new = pd.DataFrame(rows)
    old = pd.read_csv(path)
    pd.concat([old[~old.sheet_id.isin(new.sheet_id)], new], ignore_index=True).to_csv(path, index=False)


# ---------------------------------------------------------------------------
def cmd_record(cfg, sheet_id: str, round_: str, default: str, sets: list[str]) -> None:
    """Every image on the viewed sheet gets `default` unless overridden by
    --set "POS=STATUS[:reason[:confused_with[:note]]]"."""
    assert round_ in ROUND_ORDER[2:], round_
    idx = pd.read_csv(p(cfg, "splits") / "review" / "sheet_index.csv")
    sheet = idx[idx.sheet_id == sheet_id]
    assert len(sheet), f"unknown sheet {sheet_id}"
    h = load_history(cfg)
    assert not ((h.sheet_id == sheet_id) & (h.review_round == round_)).any(), \
        f"{sheet_id} already recorded in {round_}"
    over = {}
    for s in sets:
        pos, rest = s.split("=", 1)
        status, reason, conf, note = (rest.split(":", 3) + ["", "", ""])[:4]
        assert status in STATUSES - {"UNREVIEWED"}, status
        assert status != "REJECT" or reason in REASONS, f"bad reason {reason}"
        assert int(pos) in set(sheet.position), f"position {pos} not on sheet"
        over[int(pos)] = (status, reason, conf, note)
    method = "ai_individual_inspection" if sheet_id.startswith("detail_") else "ai_contact_sheet_large"
    rows = []
    for r in sheet.itertuples():
        status, reason, conf, note = over.get(r.position, (default, "", "", ""))
        rows.append({"image_id": r.image_id, "original_class": r.class_name,
                     "updated_status": status, "reason": reason, "confused_with": conf,
                     "review_method": method, "review_round": round_, "reviewer": "claude_ai",
                     "rubric_version": "2.0", "sheet_id": sheet_id, "position": r.position,
                     "notes": note})
    append_events(cfg, rows)
    print(sheet_id, pd.Series([r["updated_status"] for r in rows]).value_counts().to_dict())


def cmd_status(cfg) -> None:
    cur = current_status(cfg)
    df = pool_frame(cfg)
    df = df[df.technical_status == "PASS"]
    df["status"] = df.image_id.map(cur.updated_status).fillna("UNREVIEWED")
    t = pd.crosstab(df.class_name, df.status).reindex(cfg["classes"])
    print(t.to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    s2 = sub.add_parser("second-review")
    s2.add_argument("--input", default="data/splits/review/second_review_chatgpt_input.csv")
    ss = sub.add_parser("sheets")
    ss.add_argument("--source", choices=["pool", "accept", "recheck", "ids"], required=True)
    ss.add_argument("--class-name", default="")
    ss.add_argument("--ids", default="", help="comma-separated ImageIDs (source=ids)")
    ss.add_argument("--first", type=int, default=1)
    ss.add_argument("--last", type=int, default=1)
    ss.add_argument("--per-sheet", type=int, default=24)
    ss.add_argument("--cols", type=int, default=6)
    ss.add_argument("--tile", type=int, default=240)
    sr = sub.add_parser("record")
    sr.add_argument("--sheet", required=True)
    sr.add_argument("--round", required=True)
    sr.add_argument("--default", default="ACCEPT")
    sr.add_argument("--set", action="append", default=[])
    sub.add_parser("status")
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "init":
        cmd_init(cfg)
    elif a.cmd == "second-review":
        cmd_second_review(cfg, a.input)
    elif a.cmd == "sheets":
        cmd_sheets(cfg, a.source, a.class_name, a.first, a.last, a.per_sheet, a.cols, a.tile,
                   a.ids)
    elif a.cmd == "record":
        cmd_record(cfg, a.sheet, a.round, a.default, a.set)
    elif a.cmd == "status":
        cmd_status(cfg)


if __name__ == "__main__":
    main()

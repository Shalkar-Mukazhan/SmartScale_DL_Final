"""Human quality-control audit sample (Phase 5).

Draws 20 random images per class (seed 42) from the final selected dataset
(all have the AI decision ACCEPT), renders one contact sheet per class and writes
an empty review template. The author fills `human_decision` (ACCEPT / REJECT)
and `notes` by hand; the result estimates the error rate of the AI review.

Usage:  python scripts/human_audit.py            (refuses to overwrite a filled template)
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import ROOT, load_config
from sheets import render_grid

PER_CLASS = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing template")
    args = ap.parse_args()

    cfg = load_config()
    template = ROOT / "data" / "splits" / "human_audit.csv"
    if template.exists() and not args.force:
        old = pd.read_csv(template, dtype=str, keep_default_na=False)
        if (old.human_decision != "").any():
            raise SystemExit("human_audit.csv already contains human decisions; not overwritten.")

    manifest = pd.read_csv(ROOT / "data" / "splits" / "dataset_manifest.csv")
    sample = pd.concat([
        manifest[manifest.class_name == c].sample(PER_CLASS, random_state=cfg["seed"])
        for c in cfg["classes"]
    ])

    out_dir = ROOT / "results" / "figures" / "human_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cfg["classes"]:
        rows = sample[sample.class_name == c]
        items = [{"crop": ROOT / r.file_path,
                  "label1": f"{k + 1:02d}  {r.image_id}",
                  "label2": f"{r.split}  {str(r.title)[:30]}"}
                 for k, r in enumerate(rows.itertuples())]
        render_grid(items, out_dir / f"human_audit_{c}.png",
                    header=f"Human audit sample: {c} (20 random selected images, seed {cfg['seed']})",
                    cols=5, tile=260)

    table = pd.DataFrame({
        "image_id": sample.image_id.values,
        "class_name": sample.class_name.values,
        "split": sample.split.values,
        "sheet_position": [i % PER_CLASS + 1 for i in range(len(sample))],
        "ai_decision": sample.visual_status.values,
        "human_decision": "",
        "notes": "",
    })
    table.to_csv(template, index=False)
    print(f"{len(table)} images -> {template.relative_to(ROOT)}; sheets in {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

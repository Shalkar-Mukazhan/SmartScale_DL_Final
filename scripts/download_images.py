"""Download Open Images photos from the public CVDF mirror (no account needed).

Features:
  * controlled parallelism (ThreadPoolExecutor, `download.workers` threads)
  * retries with exponential backoff + jitter
  * resume: a file appears under its final name ONLY after verification,
    so existing files are skipped on a re-run
  * integrity: Content-Length must match, MD5 must equal the S3 ETag,
    and Pillow must be able to decode the image
  * every attempt outcome is appended to download_log.csv

Usage:
  python scripts/download_images.py --list data/splits/pilot/pilot_sample.csv
  python scripts/download_images.py --list data/splits/candidates.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from common import ROOT, load_config, md5_hex, p


def verify_bytes(data: bytes, expected_len: int | None, etag: str | None) -> str | None:
    """Return an error message, or None if the downloaded bytes look correct."""
    if expected_len is not None and len(data) != expected_len:
        return f"length {len(data)} != Content-Length {expected_len}"
    # S3 ETag is the hex MD5 for single-part uploads (no '-' in the tag)
    if etag and "-" not in etag and md5_hex(data) != etag:
        return "MD5 does not match ETag"
    try:
        Image.open(io.BytesIO(data)).verify()   # structural check of the JPEG
    except Exception as e:  # noqa: BLE001 - any decode problem is a failure
        return f"Pillow cannot decode: {e}"
    return None


def download_one(url: str, dest, cfg: dict) -> dict:
    """Download a single file with retries. Returns a log record."""
    d = cfg["download"]
    if dest.exists():
        return {"status": "skipped_exists", "attempts": 0, "error": ""}
    last_error = ""
    for attempt in range(1, d["max_retries"] + 1):
        try:
            r = requests.get(url, timeout=d["timeout_seconds"])
            if r.status_code == 404:          # permanent: no point retrying
                return {"status": "failed", "attempts": attempt, "error": "HTTP 404"}
            r.raise_for_status()
            length = r.headers.get("Content-Length")
            etag = r.headers.get("ETag", "").strip('"') or None
            err = verify_bytes(r.content, int(length) if length else None, etag)
            if err:
                raise ValueError(err)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(dest)                  # atomic: final name == verified file
            return {"status": "ok", "attempts": attempt, "error": "",
                    "bytes": len(r.content), "etag_md5_match": bool(etag and "-" not in etag)}
        except Exception as e:  # noqa: BLE001
            last_error = str(e)[:200]
            wait = d["backoff_seconds"] * 2 ** (attempt - 1) + random.uniform(0, 0.5)
            time.sleep(wait)
    return {"status": "failed", "attempts": d["max_retries"], "error": last_error}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="CSV with image_id and cvdf_url columns")
    args = ap.parse_args()
    cfg = load_config()

    items = pd.read_csv(ROOT / args.list)[["image_id", "cvdf_url"]].drop_duplicates("image_id")
    out_dir = p(cfg, "oi_images")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = p(cfg, "oi_root") / "download_log.csv"
    new_log = not log_path.exists()

    todo = [(r.image_id, r.cvdf_url, out_dir / f"{r.image_id}.jpg") for r in items.itertuples()]
    counts: dict[str, int] = {}
    with open(log_path, "a", newline="") as logf, \
            ThreadPoolExecutor(max_workers=cfg["download"]["workers"]) as pool:
        w = csv.DictWriter(logf, fieldnames=["timestamp", "image_id", "status", "attempts",
                                             "bytes", "etag_md5_match", "error"])
        if new_log:
            w.writeheader()
        futures = {pool.submit(download_one, url, dest, cfg): iid for iid, url, dest in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download", mininterval=10):
            rec = fut.result()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if rec["status"] != "skipped_exists":   # log only real attempts
                w.writerow({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "image_id": futures[fut], "bytes": rec.get("bytes", ""),
                            "etag_md5_match": rec.get("etag_md5_match", ""), **{
                                k: rec[k] for k in ("status", "attempts", "error")}})
    print("summary:", counts, "| files in folder:", len(list(out_dir.glob("*.jpg"))))


if __name__ == "__main__":
    main()

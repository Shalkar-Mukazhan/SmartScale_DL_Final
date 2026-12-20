"""Privacy audit and redaction for everything that may be published on GitHub.

    python scripts/privacy_audit.py scan      # report problems, change nothing
    python scripts/privacy_audit.py redact    # replace e-mail addresses in metadata CSVs

scan  - checks every publishable text file (CSV, notebooks, Markdown, code, configs)
        for e-mail addresses, local absolute paths, the local user name, and
        credential-like strings, and every publishable JPEG for EXIF/GPS metadata.
        Matched values are NEVER printed (only file, line and category), so the
        report itself does not leak them. Writes results/tables/privacy_audit.csv.
redact - some Flickr authors use an e-mail address as their display name. In the
        current metadata CSVs (data/splits, results/tables) such values are replaced
        by a stable pseudonym "redacted_email_author_<8 hex>" (the same author always
        gets the same pseudonym, so author-based split groups stay identical).
        Attribution is kept through landing_url and author_profile_url.
        The original files are copied first to data/private/metadata_originals/
        (git-ignored), so nothing is lost. Run it again after regenerating metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                                 # noqa: E402
from PIL import Image                                               # noqa: E402

from src.utils import ROOT, timestamp                               # noqa: E402

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_KEYS = re.compile(r"(\bsk-[A-Za-z0-9]{20,}|\bghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
                         r"\bAKIA[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----)")      # case-sensitive
SECRET_ASSIGN = re.compile(r"(api[_-]?key|token|password|secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.I)
ABS_PATH = re.compile(r"(/Users/[^/\s\"']+|/home/[^/\s\"']+|[A-Z]:\\\\?Users\\\\?[^\\\s\"']+)")
BASE64_LINE = re.compile(r'^\s*"?(image/png"\s*:\s*")?[A-Za-z0-9+/=]{200,}(\\n)?"?,?\s*$')
ALLOWED_EMAILS = {"noreply@anthropic.com", "git@github.com"}   # not personal
TEXT_SUFFIXES = {".csv", ".md", ".py", ".yaml", ".yml", ".json", ".txt", ".ipynb", ".cfg", ".toml"}
# Folders that would be published (everything else stays local / is git-ignored)
PUBLISHABLE = ["README.md", "requirements.txt", ".gitignore", "configs", "docs", "src", "scripts",
               "tests", "notebooks", "data/splits", "data/test_public", "data/stress_test",
               "results", "weights/README.md"]
REDACT_DIRS = ["data/splits", "results/tables"]


def ignored_prefixes(root: Path) -> list[str]:
    """Directory patterns from .gitignore (simple 'folder/' lines are enough here)."""
    lines = (root / ".gitignore").read_text().splitlines() if (root / ".gitignore").exists() else []
    return [l.strip().rstrip("/") for l in lines if l.strip().endswith("/") and not l.startswith("#")]


def publishable_files(root: Path = ROOT) -> list[Path]:
    skip = ignored_prefixes(root)
    out = []
    for entry in PUBLISHABLE:
        base = root / entry
        files = [base] if base.is_file() else (list(base.rglob("*")) if base.exists() else [])
        for f in files:
            rel = f.relative_to(root).as_posix()
            if f.is_file() and not any(rel == s or rel.startswith(s + "/") or f"/{s}/" in f"/{rel}"
                                       for s in skip) and "__pycache__" not in rel:
                out.append(f)
    return sorted(set(out))


def scan(root: Path = ROOT, write_report: bool = True) -> pd.DataFrame:
    user = Path.home().name
    findings = []
    for f in publishable_files(root):
        rel = f.relative_to(root).as_posix()
        if f.suffix.lower() in TEXT_SUFFIXES:
            for no, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                if f.suffix == ".ipynb" and BASE64_LINE.match(line):
                    continue                                       # embedded base64 image data
                if any(e not in ALLOWED_EMAILS for e in EMAIL.findall(line)):
                    findings.append((rel, no, "email address"))
                if ABS_PATH.search(line) and rel != "scripts/privacy_audit.py":   # own patterns
                    findings.append((rel, no, "local absolute path"))
                if len(user) > 2 and re.search(rf"\b{re.escape(user)}\b", line):
                    findings.append((rel, no, "local user name"))
                if SECRET_KEYS.search(line) or SECRET_ASSIGN.search(line):
                    findings.append((rel, no, "possible credential"))
        elif f.suffix.lower() in {".jpg", ".jpeg"}:
            try:
                with Image.open(f) as img:
                    if len(img.getexif()) or img.info.get("exif"):
                        findings.append((rel, 0, "JPEG with EXIF metadata"))
            except Exception:                                    # noqa: BLE001
                findings.append((rel, 0, "unreadable image"))
        elif f.suffix.lower() in {".heic", ".heif"}:
            findings.append((rel, 0, "original HEIC photo in a publishable folder"))
    report = pd.DataFrame(findings, columns=["file", "line", "category"])
    if write_report:
        out = root / "results" / "tables" / "privacy_audit.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
    return report


def pseudonym(email: str) -> str:
    return "redacted_email_author_" + hashlib.sha256(email.lower().encode()).hexdigest()[:8]


def redact(root: Path = ROOT) -> list[str]:
    """Replace e-mail addresses in metadata CSVs; originals are backed up privately first."""
    backup = root / "data" / "private" / "metadata_originals" / timestamp().replace(":", "")
    changed = []
    skip = ignored_prefixes(root)
    for d in REDACT_DIRS:
        for f in sorted((root / d).rglob("*.csv")) if (root / d).exists() else []:
            rel = f.relative_to(root).as_posix()
            if any(rel.startswith(s + "/") for s in skip):         # git-ignored (e.g. archive)
                continue
            text = f.read_text(encoding="utf-8")
            emails = {e for e in EMAIL.findall(text) if e not in ALLOWED_EMAILS}
            if not emails:
                continue
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, backup / rel)                          # private copy of the original
            for e in emails:
                text = text.replace(e, pseudonym(e))
            f.write_text(text, encoding="utf-8")
            changed.append(rel)
    return changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "redact"])
    args = ap.parse_args()
    if args.step == "redact":
        changed = redact()
        print(f"redacted {len(changed)} file(s): {changed}")
        print("originals copied to data/private/metadata_originals/ (git-ignored)")
    report = scan()
    print(f"\n{len(report)} finding(s) in publishable files (values not shown):")
    if len(report):
        print(report.groupby(["category", "file"]).size().rename("lines").to_string())
    return 0 if report.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""SYNTHETIC test fixtures (temporary folders only). Nothing here is real data."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.testset import CONDITIONS
from src.utils import CLASS_NAMES, sha256_file

LIGHT_PACK = list(CONDITIONS)          # [(normal, none), (normal, transparent), (low, none), (low, transparent)]


def make_test_set(root: Path, objects_per_class: int = 10, freeze: bool = False) -> pd.DataFrame:
    """Create root/data/test_public with tiny but REAL, all-different JPEG files."""
    rng = np.random.default_rng(0)
    rows = []
    for label in CLASS_NAMES:
        for k in range(1, objects_per_class + 1):
            oid = f"{label}_{k:02d}"
            for lighting, packaging in LIGHT_PACK:
                image_id = f"{oid}_{lighting}_{packaging}"
                rel = f"data/test_public/images/{label}/{image_id}.jpg"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(root / rel)
                rows.append({"image_id": image_id, "file_path": rel, "true_label": label,
                             "object_id": oid, "lighting": lighting, "packaging": packaging,
                             "background": "table", "angle": "top", "sha256": sha256_file(root / rel),
                             "condition": CONDITIONS[(lighting, packaging)],
                             "composition": "single_instance", "human_confirmed": "true"})
    m = pd.DataFrame(rows)
    m.to_csv(root / "data/test_public/test_manifest.csv", index=False)
    if freeze:
        from src.testset import freeze_test_set
        freeze_test_set(root, known_hashes=set())
    return m


def git(root: Path, *args: str) -> str:
    env_user = ["-c", "user.name=Synthetic Tester", "-c", "user.email=" + "tester" + "@" + "example.invalid",
                "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(root), *env_user, *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def make_git_repo(root: Path, remote: str | None = "https://github.com/someone/produce-test.git") -> str:
    """Temporary git repository with the frozen test set committed. Returns the commit SHA."""
    git(root, "init", "-q")
    if remote:
        git(root, "remote", "add", "origin", remote)
    git(root, "add", "data/test_public")
    git(root, "commit", "-q", "-m", "synthetic freeze")
    return git(root, "rev-parse", "HEAD")

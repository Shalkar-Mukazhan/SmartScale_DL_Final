"""Check the exported smartphone test set WITHOUT freezing it.

    python scripts/validate_phone_test.py

Runs the same checks as the freeze step and the training preflight
(src/testset.py) on data/test_public/test_manifest.csv and prints every problem
with its image_id, plus the counts per class, object and condition.
Exit code 0 = valid, 1 = problems found.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.testset import read_manifest, summarize, test_dir, validate_manifest   # noqa: E402


def main() -> int:
    manifest = test_dir() / "test_manifest.csv"
    if not manifest.exists():
        print("no data/test_public/test_manifest.csv yet (run scripts/prepare_phone_test.py export)")
        return 1
    m = read_manifest(manifest)
    print(json.dumps(summarize(m), indent=2))
    problems = validate_manifest(m)
    if problems:
        print(f"\n{len(problems)} problem(s):\n  - " + "\n  - ".join(problems))
        return 1
    print("\nVALID - ready for scripts/freeze_test_set.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

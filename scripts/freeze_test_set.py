"""Freeze the smartphone test set (run by the author AFTER labelling and export).

    python scripts/freeze_test_set.py

Uses the same validator as the training preflight (src/testset.py). If any check
fails, the problems are printed with image_ids and NOTHING is written. Otherwise the
manifest gets its sha256 column and FREEZE.json is created. Then commit and push
data/test_public and record the commit in configs/test_freeze.yaml
(see docs/evaluation_protocol.md, section 1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # make `src` importable

from src.testset import TestSetError, freeze_test_set                # noqa: E402


def main() -> int:
    try:
        freeze = freeze_test_set()
    except TestSetError as e:
        print(e)
        print("\nNothing was written. Fix the problems and run the command again.")
        return 1
    print(json.dumps(freeze, indent=2))
    print("\nNext: git add data/test_public && git commit && git push, then fill configs/test_freeze.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

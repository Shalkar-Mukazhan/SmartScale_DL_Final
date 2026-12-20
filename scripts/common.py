"""Shared helpers for the data-preparation scripts.

Kept deliberately small: config loading, the fixed class mapping,
hashing, and a guard that prevents writing into protected folders.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import yaml

# Project root = parent of the scripts/ folder
ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/data.yaml") -> dict:
    """Read the YAML configuration file."""
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(cfg: dict, key: str) -> Path:
    """Absolute path for a key from cfg['paths'], checked against protected dirs."""
    path = (ROOT / cfg["paths"][key]).resolve()
    assert_not_protected(path, cfg)
    return path


def assert_not_protected(path: Path, cfg: dict) -> None:
    """Raise if `path` lies inside data/private, data/test_public or data/stress_test."""
    path = Path(path).resolve()
    for d in cfg["protected_dirs"]:
        prot = (ROOT / d).resolve()
        if path == prot or prot in path.parents:
            raise PermissionError(f"Refusing to touch protected directory: {path}")


# ---------------------------------------------------------------------------
# Class mapping: list order in the config IS the class_id.
# ---------------------------------------------------------------------------
def class_to_id(cfg: dict) -> dict[str, int]:
    return {name: i for i, name in enumerate(cfg["classes"])}


def save_class_mapping(cfg: dict) -> Path:
    """Write data/splits/class_mapping.json (used by every later stage)."""
    out = p(cfg, "splits") / "class_mapping.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    mapping = {
        "class_to_id": class_to_id(cfg),
        "id_to_class": {str(i): n for n, i in class_to_id(cfg).items()},
        "openimages_mid": cfg["openimages"]["mids"],
        "note": "Fixed mapping. Do not use torchvision ImageFolder alphabetical order.",
    }
    out.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of the file bytes (exact-duplicate detection, integrity)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_hex(data: bytes) -> str:
    """MD5 as hex (S3 ETag format for single-part uploads)."""
    return hashlib.md5(data).hexdigest()


def md5_b64(data: bytes) -> str:
    """MD5 as base64 (format of Open Images 'OriginalMD5')."""
    return base64.b64encode(hashlib.md5(data).digest()).decode()

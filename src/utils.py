"""Small helpers shared by the training and evaluation code.

Contents: project paths, YAML loading, the fixed class mapping, random seeds,
device selection, parameter counting, hardware description and file hashing.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

# Project root = parent of the src/ folder (works from any working directory)
ROOT = Path(__file__).resolve().parents[1]
CLASS_MAPPING_FILE = ROOT / "data" / "splits" / "class_mapping.json"


# ---------------------------------------------------------------------------
# Configuration and class mapping
# ---------------------------------------------------------------------------
def load_yaml(path: str | Path) -> dict:
    """Read a YAML file. Relative paths are relative to the project root."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_class_names() -> list[str]:
    """Class names ordered by class_id, read from the frozen class_mapping.json.

    We never derive labels from folder names in alphabetical order
    (torchvision ImageFolder would give apple, banana, cucumber, orange, tomato).
    """
    with open(CLASS_MAPPING_FILE, "r", encoding="utf-8") as f:
        mapping = json.load(f)["class_to_id"]
    names = sorted(mapping, key=mapping.get)          # sort names by their id
    assert [mapping[n] for n in names] == list(range(len(names))), "ids must be 0..K-1"
    return names


CLASS_NAMES = load_class_names()                       # ['apple', 'banana', 'orange', 'tomato', 'cucumber']
NUM_CLASSES = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS share torch.manual_seed)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                            # also seeds the MPS and CUDA generators
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible seed (only used if num_workers > 0)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Random generator that controls the shuffling order of a DataLoader."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
def get_device(preferred: str = "auto") -> torch.device:
    """MPS (Apple GPU) if available, else CUDA, else CPU."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def hardware_info(device: torch.device) -> str:
    """One-line description of the machine, stored with every run."""
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip() or chip
        except OSError:
            pass
    return (f"{chip}; {platform.system()} {platform.mac_ver()[0] or platform.release()}; "
            f"device={device.type}; torch={torch.__version__}")


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """(total parameters, trainable parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes (used for checkpoints and the test-set freeze)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def relative(path: str | Path) -> str:
    """Path relative to the project root (no private absolute paths in logs)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)

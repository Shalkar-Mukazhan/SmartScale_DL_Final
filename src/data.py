"""Dataset, preprocessing and DataLoaders.

Preprocessing is shared by training, validation, the future smartphone test and
the future webcam application, so every image is prepared in exactly the same way:

    letterbox (resize longer side to 224, pad to 224 x 224, aspect ratio preserved)
    -> [training only: random flip, small rotation/shift/scale, brightness/contrast]
    -> tensor in [0, 1] -> ImageNet normalization
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils import CLASS_NAMES, ROOT, make_generator, seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Padding colour = ImageNet mean, so padded pixels become ~0 after normalization
PAD_FILL = tuple(round(255 * m) for m in IMAGENET_MEAN)      # (124, 116, 104)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
class LetterboxResize:
    """Resize so that the longer side equals `size`, then pad to size x size.

    Unlike a direct resize it does not squeeze elongated products (bananas,
    cucumbers), and unlike a center crop it does not cut off their ends.
    """

    def __init__(self, size: int = 224, fill: tuple[int, int, int] = PAD_FILL):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / max(w, h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(img, ((self.size - new_w) // 2, (self.size - new_h) // 2))   # centred
        return canvas


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing for validation, smartphone test and webcam."""
    return transforms.Compose([
        LetterboxResize(image_size),
        transforms.ToTensor(),                                 # HWC uint8 -> CHW float in [0, 1]
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_train_transform(aug: dict, image_size: int = 224) -> transforms.Compose:
    """Random augmentation for training images only (parameters from the config)."""
    return transforms.Compose([
        LetterboxResize(image_size),
        transforms.RandomHorizontalFlip(p=aug["hflip_p"]),
        transforms.RandomAffine(degrees=aug["rotation_deg"],
                                translate=(aug["translate"], aug["translate"]),
                                scale=(aug["scale_min"], aug["scale_max"]),
                                fill=PAD_FILL),
        transforms.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"]),  # no hue
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def preprocess_image(img: Image.Image, image_size: int = 224) -> torch.Tensor:
    """One PIL image -> batch tensor 1 x 3 x 224 x 224 (for the future webcam app)."""
    return build_eval_transform(image_size)(img.convert("RGB")).unsqueeze(0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_split(split: str, splits_csv: str | Path = "data/splits/splits.csv") -> pd.DataFrame:
    """Rows of splits.csv for 'train' or 'val' with columns image_id, class_id, file_path."""
    df = pd.read_csv(ROOT / splits_csv)
    df = df[df.split == split].reset_index(drop=True)
    # The class_id column must agree with the frozen mapping
    assert (df.class_name.map(CLASS_NAMES.index) == df.class_id).all(), "class mapping mismatch"
    return df


class ImageDataset(Dataset):
    """Images listed in a DataFrame with columns `file_path` and `class_id`.

    Used for training/validation (from splits.csv) and later for the smartphone
    test (from its own manifest), so both are read in the same way.
    """

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = [ROOT / p for p in df.file_path]
        self.labels = df.class_id.astype(int).tolist()
        self.image_ids = df.image_id.astype(str).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def make_loaders(cfg: dict, seed: int) -> tuple[DataLoader, DataLoader]:
    """Training loader (shuffled, augmented) and validation loader (fixed order)."""
    size = cfg["data"]["image_size"]
    train_ds = ImageDataset(load_split("train"), build_train_transform(cfg["augmentation"], size))
    val_ds = ImageDataset(load_split("val"), build_eval_transform(size))
    common = dict(batch_size=cfg["training"]["batch_size"],
                  num_workers=cfg["data"]["num_workers"], worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, shuffle=True, generator=make_generator(seed), **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


def class_weights_from_train(train_labels: list[int]) -> torch.Tensor:
    """w_c = N_train / (K * N_train_c), computed from training labels only."""
    counts = torch.bincount(torch.tensor(train_labels), minlength=len(CLASS_NAMES)).float()
    assert (counts > 0).all(), "every class needs at least one training image"
    return counts.sum() / (len(CLASS_NAMES) * counts)

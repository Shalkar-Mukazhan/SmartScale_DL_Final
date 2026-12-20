"""Experimental multi-product support: OpenCV region extraction + per-region classification.

IMPORTANT: our models are single-label five-class classifiers, not object detectors.
Here every candidate region is cropped and classified SEPARATELY with the same frozen
model, temperature and threshold. Nothing is trained. Heuristics (plain background,
separated objects) can fail; the result is never part of the research Macro-F1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

MIN_SIDE_PX = 24                          # manual boxes smaller than this are rejected


@dataclass
class DetectionParams:
    sensitivity: float = 28.0             # min Lab colour distance from the background (0-255 scale)
    min_area_frac: float = 0.015          # a region must cover >= 1.5 % of the image
    padding_frac: float = 0.08            # crop margin around the box
    max_regions: int = 8
    split_touching: bool = False          # watershed split of touching objects
    iou_suppress: float = 0.5
    max_foreground_frac: float = 0.85     # more foreground than this = unreliable segmentation


@dataclass
class Region:
    box: tuple[int, int, int, int]        # x0, y0, x1, y1 in ORIGINAL image pixels
    area: int = 0
    source: str = "auto"


@dataclass
class Detection:
    regions: list[Region]
    reliable: bool
    reason: str = ""
    mask: np.ndarray | None = field(default=None, repr=False)


# ------------------------------------------------------------------ automatic detection
def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(rgb, (7, 7), 0), cv2.COLOR_RGB2LAB).astype(np.float32)


def foreground_mask(rgb: np.ndarray, params: DetectionParams, background: np.ndarray | None = None):
    """Binary mask of pixels that differ from the background colour (or reference image)."""
    lab = _lab(rgb)
    if background is not None:
        if background.shape != rgb.shape:
            raise ValueError("background image must have the same size as the photograph")
        dist = np.linalg.norm(lab - _lab(background), axis=2)
    else:                                 # plain-surface assumption: the border is background
        h, w = rgb.shape[:2]
        b = max(2, min(h, w) // 20)
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    mask = (dist >= params.sensitivity).astype(np.uint8) * 255
    k = max(3, min(rgb.shape[:2]) // 60) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # remove specks
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)      # fill small holes


def _split_watershed(mask: np.ndarray) -> np.ndarray:
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, peaks = cv2.threshold(dist, 0.5 * dist.max(), 255, 0) if dist.max() > 0 else (0, mask * 0)
    n, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    markers = markers + 1
    markers[(mask > 0) & (peaks == 0)] = 0                      # unknown area
    markers[mask == 0] = 1                                      # background
    cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
    out = np.where(markers > 1, 255, 0).astype(np.uint8)
    return out


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def suppress_duplicates(regions: list[Region], thresh: float) -> list[Region]:
    """Keep the larger box when two boxes overlap strongly or one contains the other."""
    kept: list[Region] = []
    for r in sorted(regions, key=lambda r: r.area, reverse=True):
        def contained(a, b):                                    # a inside b
            return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]
        if not any(iou(r.box, k.box) > thresh or contained(r.box, k.box) for k in kept):
            kept.append(r)
    return kept


def detect_regions(rgb: np.ndarray, params: DetectionParams | None = None,
                   background: np.ndarray | None = None) -> Detection:
    params = params or DetectionParams()
    h, w = rgb.shape[:2]
    mask = foreground_mask(rgb, params, background)
    if params.split_touching and mask.any():
        mask = _split_watershed(mask)
    frac = float((mask > 0).mean())
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area >= params.min_area_frac * h * w:
            regions.append(Region((int(x), int(y), int(x + bw), int(y + bh)), int(area)))
    regions = suppress_duplicates(regions, params.iou_suppress)[:params.max_regions]
    reliable, reason = True, ""
    if frac > params.max_foreground_frac:
        reliable, reason = False, "almost the whole image is foreground (lighting change or no plain background)"
    elif not regions:
        reason = "no region above the minimum size"
    return Detection(regions, reliable, reason, mask)


def pad_box(box, padding_frac: float, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Enlarge a box by a fraction of its size, clipped to the image (width, height)."""
    x0, y0, x1, y1 = box
    px, py = int((x1 - x0) * padding_frac), int((y1 - y0) * padding_frac)
    return (max(0, x0 - px), max(0, y0 - py), min(size[0], x1 + px), min(size[1], y1 + py))


def crop_region(image: Image.Image, box, padding_frac: float = 0.0) -> Image.Image:
    return image.crop(pad_box(box, padding_frac, image.size))


# ------------------------------------------------------------------ manual regions: coordinates
@dataclass
class ViewGeometry:
    """How an image of (img_w, img_h) is letterboxed into a canvas of (canvas_w, canvas_h)."""
    img_w: int
    img_h: int
    canvas_w: int
    canvas_h: int

    @property
    def scale(self) -> float:
        return min(self.canvas_w / self.img_w, self.canvas_h / self.img_h)

    @property
    def offset(self) -> tuple[float, float]:
        s = self.scale
        return (self.canvas_w - self.img_w * s) / 2, (self.canvas_h - self.img_h * s) / 2

    def to_image(self, cx: float, cy: float) -> tuple[float, float]:
        ox, oy = self.offset
        return (cx - ox) / self.scale, (cy - oy) / self.scale

    def to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        ox, oy = self.offset
        return ix * self.scale + ox, iy * self.scale + oy


def canvas_box_to_image_box(c0, c1, geom: ViewGeometry, mirrored: bool = False):
    """Two canvas corners -> clipped box in image pixels, or None if outside/too small."""
    (x0, y0), (x1, y1) = geom.to_image(*c0), geom.to_image(*c1)
    if mirrored:                          # only for a mirrored LIVE view; captures are not mirrored
        x0, x1 = geom.img_w - x0, geom.img_w - x1
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(geom.img_w, x1), min(geom.img_h, y1)
    if x1 - x0 < MIN_SIDE_PX or y1 - y0 < MIN_SIDE_PX:
        return None
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


# ------------------------------------------------------------------ per-region classification
def classify_regions(predictor, image: Image.Image, regions: list[Region], padding_frac: float = 0.0) -> list[dict]:
    """Run the SAME frozen model on every crop; one result dict per region."""
    out = []
    for i, r in enumerate(regions, 1):
        res = predictor.predict(crop_region(image, r.box, padding_frac))
        res.update(region_id=i, box=r.box, source=r.source)
        out.append(res)
    return out


# ------------------------------------------------------------------ diagnostics: whole frame vs one crop
def top_k(probabilities: dict, k: int = 3) -> list[tuple[str, float]]:
    """The k most probable classes, highest first."""
    return sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)[:k]


def frame_vs_crop(predictor, image: Image.Image, box: tuple[int, int, int, int]) -> dict:
    """Run ONE model on the whole frame and on one rectangle (image pixels) of the same frame.

    Purely diagnostic: nothing is stored, nothing is written to disk, no transaction changes.
    The selected product is never passed to the model.
    """
    w, h = image.size
    x0, y0, x1, y1 = (int(v) for v in box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"box {box} is outside the {w}×{h} image")
    crop = image.crop((x0, y0, x1, y1))
    out = {}
    for name, img in (("frame", image), ("crop", crop)):
        p = predictor.predict(img)
        out[name] = {"image": img, "size": img.size, "predicted": p["predicted_product"],
                     "raw_confidence": p["raw_confidence"], "calibrated_confidence": p["calibrated_confidence"],
                     "top3": top_k(p["probabilities"]), "latency_ms": p["latency_ms"]}
    out["box"] = (x0, y0, x1, y1)
    return out

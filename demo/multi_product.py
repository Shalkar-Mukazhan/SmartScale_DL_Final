"""Manual product regions and per-region classification.

IMPORTANT: our models are single-label five-class classifiers, not object detectors.
In Manual Regions mode the user draws rectangles; every rectangle is cropped and classified
SEPARATELY with the same frozen model, temperature and threshold. Nothing is trained and the
result is never part of the research Macro-F1.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

MIN_SIDE_PX = 24                          # manual boxes smaller than this are rejected


@dataclass
class Region:
    box: tuple[int, int, int, int]        # x0, y0, x1, y1 in ORIGINAL image pixels
    area: int = 0
    source: str = "manual"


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

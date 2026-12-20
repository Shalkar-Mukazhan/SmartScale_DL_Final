"""Contact-sheet rendering with Pillow (Phase 4).

Two layouts:
  render_grid    many crops on one page, each tile large enough to tell apart
                 similar products (cucumber vs zucchini, orange vs grapefruit).
  render_detail  ONE image: full photo with the red box + the enlarged crop,
                 used for individual inspection of uncertain cases.

Pillow is used instead of matplotlib because it gives exact pixel control
(tile size = what the reviewer actually sees) and is much faster.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/System/Library/Fonts/Helvetica.ttc"   # macOS system font
BG = (255, 255, 255)
TILE_BG = (235, 235, 235)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:                                # other OS: Pillow's built-in font
        return ImageFont.load_default(size)


def fit(img: Image.Image, w: int, h: int, max_upscale: float = 3.0) -> Image.Image:
    """Resize keeping the aspect ratio so that the image fits into w x h."""
    s = min(w / img.width, h / img.height, max_upscale)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                      Image.LANCZOS)


def render_grid(items: list[dict], out_path: Path, header: str, cols: int = 6,
                tile: int = 240, lines: int = 2) -> None:
    """items: dicts with keys 'crop' (path), 'label1', 'label2' (strings).
    Tiles are numbered 1..n in reading order (left->right, top->bottom)."""
    f_lab, f_head = font(13), font(18)
    lab_h = 17 * lines + 4
    rows = -(-len(items) // cols)                      # ceil division
    W, H = cols * (tile + 8) + 8, 34 + rows * (tile + lab_h + 8)
    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)
    d.text((8, 7), header, fill=(0, 0, 0), font=f_head)
    for k, it in enumerate(items):
        x = 8 + (k % cols) * (tile + 8)
        y = 34 + (k // cols) * (tile + lab_h + 8)
        d.rectangle([x, y, x + tile - 1, y + tile - 1], fill=TILE_BG)
        with Image.open(it["crop"]) as im:
            th = fit(im.convert("RGB"), tile, tile)
        page.paste(th, (x + (tile - th.width) // 2, y + (tile - th.height) // 2))
        d.text((x, y + tile + 2), it.get("label1", "")[:40], fill=(0, 0, 0), font=f_lab)
        if lines > 1:
            d.text((x, y + tile + 19), it.get("label2", "")[:36], fill=(90, 90, 90), font=f_lab)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path, optimize=True)


def render_detail(photo: Image.Image, box: tuple[int, int, int, int], crop_path: Path,
                  out_path: Path, header: str, panel: int = 700) -> None:
    """Full photo with red box (left) and the enlarged crop (right)."""
    f_head = font(17)
    W, H = 2 * panel + 24, panel + 44
    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)
    d.text((8, 8), header[:150], fill=(0, 0, 0), font=f_head)
    s = min(panel / photo.width, panel / photo.height)
    ph = photo.resize((round(photo.width * s), round(photo.height * s)), Image.LANCZOS)
    page.paste(ph, (8, 36))
    x0, y0, x1, y1 = (round(v * s) for v in box)
    d.rectangle([8 + x0, 36 + y0, 8 + x1, 36 + y1], outline=(255, 0, 0), width=3)
    with Image.open(crop_path) as im:
        cr = fit(im.convert("RGB"), panel, panel)
    page.paste(cr, (panel + 16, 36))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path, optimize=True)

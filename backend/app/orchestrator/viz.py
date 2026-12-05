"""XAI Heatmap + Bounding Box overlay renderer."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

from .schemas import Region


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = int(3 * sigma) * 2 + 1
    x = np.arange(k) - k // 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    g /= g.sum()
    a = np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 1, a)


def render_overlay_image(
    image: Image.Image,
    heatmap: np.ndarray | None,
    regions: list[Region],
    alpha: float = 0.45,
    draw_boxes: bool = True,
) -> Image.Image:
    """Blend a signed [-1, 1] heatmap and draw region bounding boxes onto the X-ray."""
    base = image.convert("RGB")
    w, h = base.size

    if heatmap is not None and heatmap.size > 0:
        arr = heatmap.astype(np.float32)
        arr = _blur(arr, 1.2)
        resized = np.asarray(
            Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        n = 128
        grid = np.zeros((n, n), dtype=np.float32)
        for r in regions:
            x0, y0, x1, y1 = r.bbox
            grid[int(y0 * n) : int(y1 * n), int(x0 * n) : int(x1 * n)] += r.shap_value
        grid = _blur(grid, 3.0)
        resized = np.asarray(
            Image.fromarray(grid).resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    max_abs = float(np.abs(resized).max()) or 1.0
    norm = resized / max_abs

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = (np.clip(norm, 0, 1) * 255).astype(np.uint8)       # Red = supports finding
    rgba[..., 2] = (np.clip(-norm, 0, 1) * 255).astype(np.uint8)      # Blue = argues against
    rgba[..., 3] = (np.clip(np.abs(norm), 0, 1) * alpha * 255).astype(np.uint8)

    out = Image.alpha_composite(base.convert("RGBA"), Image.fromarray(rgba, "RGBA")).convert("RGB")
    if draw_boxes and regions:
        draw = ImageDraw.Draw(out)
        for r in regions:
            x0, y0, x1, y1 = r.bbox
            colour = (255, 215, 0) if r.shap_value > 0 else (0, 200, 255)
            draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=colour, width=max(2, w // 200))
    return out


def image_to_base64_png(image: Image.Image, max_side: int = 768) -> str:
    """Encode a PIL image as a compact data:image/png;base64 string."""
    copy = image.convert("RGB")
    if max(copy.size) > max_side:
        copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"

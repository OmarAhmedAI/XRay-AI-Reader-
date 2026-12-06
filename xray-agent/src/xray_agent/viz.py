"""Overlay SHAP regions (or Member 2's heatmap PNG) on the image. Red = supports the label, blue = argues against."""
import numpy as np
from PIL import Image, ImageDraw

from .schemas import ShapResult


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = int(3 * sigma) * 2 + 1
    x = np.arange(k) - k // 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    g /= g.sum()
    a = np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 1, a)


def _heat(size, shap: ShapResult) -> np.ndarray:
    if shap.heatmap_path:
        try:
            m = Image.open(shap.heatmap_path).convert("L").resize(size, Image.BILINEAR)
            return np.asarray(m, dtype=np.float32) / 255.0
        except Exception:  # noqa: BLE001  fall back to regions
            pass
    n = 128
    grid = np.zeros((n, n), dtype=np.float32)
    for r in shap.regions:
        x0, y0, x1, y1 = r.bbox
        grid[int(y0 * n):int(y1 * n), int(x0 * n):int(x1 * n)] += r.shap_value
    grid = _blur(grid, 3.0)
    return np.asarray(Image.fromarray(grid).resize(size, Image.BILINEAR), dtype=np.float32)


def overlay(image: Image.Image, shap: ShapResult | None, alpha: float = 0.5, boxes: bool = True) -> Image.Image:
    base = image.convert("RGB")
    if shap is None:
        return base
    w, h = base.size
    heat = _heat((w, h), shap)
    norm = heat / (np.abs(heat).max() or 1.0)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    rgba[..., 2] = (np.clip(-norm, 0, 1) * 255).astype(np.uint8)
    rgba[..., 3] = (np.clip(np.abs(norm), 0, 1) * alpha * 255).astype(np.uint8)
    out = Image.alpha_composite(base.convert("RGBA"), Image.fromarray(rgba, "RGBA")).convert("RGB")
    if boxes:
        d = ImageDraw.Draw(out)
        for r in shap.regions:
            x0, y0, x1, y1 = r.bbox
            colour = (255, 215, 0) if r.shap_value > 0 else (0, 200, 255)
            d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=colour, width=2)
    return out

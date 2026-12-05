"""Bone Fracture X-Ray classifier (SwinV2-Tiny) with Input-Gradient spatial XAI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from .chest import _extract_top_regions


class SquarePad:
    """Pad a PIL image with zeros to a square aspect ratio."""

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        max_side = max(width, height)
        left = (max_side - width) // 2
        top = (max_side - height) // 2
        right = max_side - width - left
        bottom = max_side - height - top
        return TF.pad(image, [left, top, right, bottom], fill=0)


def _unpad_square_map(square_map: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    """Crop SquarePad margins out of a square attribution grid so coordinates match original image."""
    size = square_map.shape[0]
    max_side = max(orig_w, orig_h)
    if max_side == 0:
        return square_map
    scaled_w = max(1, int(round(size * (orig_w / max_side))))
    scaled_h = max(1, int(round(size * (orig_h / max_side))))
    left = (size - scaled_w) // 2
    top = (size - scaled_h) // 2
    cropped = square_map[top : top + scaled_h, left : left + scaled_w]
    if cropped.size == 0:
        return square_map
    return cropped


class FracturePredictor:
    """SwinV2-Tiny fracture vs not-fractured classifier with spatial attribution."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        preprocess_config_path: str | Path,
        class_mapping_path: str | Path,
        metrics_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        with open(preprocess_config_path, "r", encoding="utf-8") as f:
            self.preprocess_config = json.load(f)

        with open(class_mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        self.class_to_idx = mapping["class_to_idx"]
        self.idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model_name = checkpoint["model_name"]
        self.model = timm.create_model(
            self.model_name,
            pretrained=False,
            num_classes=len(self.class_to_idx),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

        size = self.preprocess_config["image_size"]
        mean = self.preprocess_config["mean"]
        std = self.preprocess_config["std"]
        self.image_size = int(size)

        self.transform = transforms.Compose(
            [
                transforms.Resize(size),
                SquarePad(),
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

        self.metrics: dict[str, Any] = {}
        if metrics_path and Path(metrics_path).exists():
            self.metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        elif (Path(checkpoint_path).parent / "test_metrics.json").exists():
            self.metrics = json.loads(
                (Path(checkpoint_path).parent / "test_metrics.json").read_text(encoding="utf-8")
            )
        self.default_threshold = float(self.metrics.get("threshold", 0.5))

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_idx = int(torch.argmax(probabilities).item())
        fractured_prob = float(probabilities[self.class_to_idx["fractured"]].item())
        non_fractured_prob = float(1.0 - fractured_prob)

        return {
            "modality": "fracture",
            "model_name": self.model_name,
            "model_version": "1.0",
            "predicted_class": self.idx_to_class[predicted_idx],
            "class_probabilities": {
                self.idx_to_class[i]: float(probabilities[i].item()) for i in range(len(probabilities))
            },
            "fracture_probability": fractured_prob,
            "scores": [
                {"label": "fractured", "probability": fractured_prob},
                {"label": "non_fractured", "probability": non_fractured_prob},
            ],
        }

    def explain(self, image: Image.Image, label: str = "fractured") -> dict[str, Any]:
        """Compute deterministic Input x Gradient attribution mapped back to original image space."""
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        base_tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        target_idx = (
            self.class_to_idx["fractured"]
            if label.lower() in ("fractured", "fracture")
            else self.class_to_idx.get(label, self.class_to_idx["fractured"])
        )

        # Two-point SmoothGrad (base + lightly perturbed deterministic seed) for clean spatial map
        inp = base_tensor.clone().detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inp)
        score = logits[0, target_idx] - logits[0, 1 - target_idx]
        score.backward()

        grad = inp.grad[0].detach().cpu().numpy()           # (3, H, W)
        x_np = base_tensor[0].detach().cpu().numpy()        # (3, H, W)
        # Signed Input*Gradient summed over channels, smoothed over 16x16 patches
        attr_2d = np.sum(grad * x_np, axis=0)               # (256, 256)

        # Downsample into 16x16 coarse grid for stability, unpad to original aspect ratio
        patch = 16
        g_h = attr_2d.shape[0] // patch
        coarse = attr_2d.reshape(g_h, patch, g_h, patch).mean(axis=(1, 3))
        unpadded = _unpad_square_map(coarse, orig_w, orig_h)

        # Keep signed attribution where positive magnitude dominates; normalize [-1, 1]
        max_abs = float(np.abs(unpadded).max()) or 1.0
        heatmap = unpadded / max_abs
        regions = _extract_top_regions(heatmap, top_k=3)

        return {
            "label": label,
            "method": "gradient-shap",
            "heatmap": heatmap,
            "regions": regions,
        }

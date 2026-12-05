"""Chest X-Ray Pneumonia/Normal classifier converted faithfully from Keras MobileNetV2 + Grad-CAM XAI."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _build_h5_layer_name_map(layers_cfg: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Map Keras Functional config layers to Keras 3 HDF5 group names."""
    prefix_map = {
        "InputLayer": "input_layer",
        "Conv2D": "conv2d",
        "DepthwiseConv2D": "depthwise_conv2d",
        "BatchNormalization": "batch_normalization",
        "ReLU": "re_lu",
        "ZeroPadding2D": "zero_padding2d",
        "Add": "add",
        "GlobalAveragePooling2D": "global_average_pooling2d",
        "Dropout": "dropout",
        "Dense": "dense",
    }
    counts: dict[str, int] = {}
    mapped: list[tuple[dict[str, Any], str]] = []
    for layer in layers_cfg:
        cls_name = layer["class_name"]
        if cls_name not in prefix_map:
            raise ValueError(f"Unsupported Keras layer class: {cls_name}")
        prefix = prefix_map[cls_name]
        idx = counts.get(prefix, 0)
        counts[prefix] = idx + 1
        h5_name = prefix if idx == 0 else f"{prefix}_{idx}"
        mapped.append((layer, h5_name))
    return mapped


class KerasMobileNetV2(nn.Module):
    """Exact PyTorch replay of the trained Keras MobileNetV2 chest X-ray model."""

    def __init__(self, layers_cfg: list[dict[str, Any]]) -> None:
        super().__init__()
        self.layers_cfg = layers_cfg
        self.ops = nn.ModuleDict()
        self.inbounds: dict[str, list[str]] = {}
        self.layer_meta: list[tuple[str, str, dict[str, Any]]] = []

        # Track channel sizes as we walk the graph
        channels: dict[str, int] = {}

        for layer in layers_cfg:
            cls_name = layer["class_name"]
            cfg = layer["config"]
            name = cfg["name"]

            parents: list[str] = []
            for node in layer.get("inbound_nodes", []):
                for arg in node.get("args", []):
                    if isinstance(arg, list):
                        for item in arg:
                            parents.append(item["config"]["keras_history"][0])
                    elif isinstance(arg, dict) and "config" in arg:
                        parents.append(arg["config"]["keras_history"][0])
            self.inbounds[name] = parents
            self.layer_meta.append((name, cls_name, cfg))

            if cls_name == "InputLayer":
                channels[name] = int(cfg["batch_shape"][-1])
            elif cls_name == "Conv2D":
                in_c = channels[parents[0]]
                out_c = int(cfg["filters"])
                k = tuple(cfg["kernel_size"])
                s = tuple(cfg["strides"])
                use_bias = bool(cfg.get("use_bias", True))
                pad = 1 if (k == (3, 3) and s == (1, 1) and cfg["padding"] == "same") else 0
                self.ops[name] = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=pad, bias=use_bias)
                channels[name] = out_c
            elif cls_name == "DepthwiseConv2D":
                in_c = channels[parents[0]]
                k = tuple(cfg["kernel_size"])
                s = tuple(cfg["strides"])
                use_bias = bool(cfg.get("use_bias", True))
                pad = 1 if (k == (3, 3) and s == (1, 1) and cfg["padding"] == "same") else 0
                self.ops[name] = nn.Conv2d(
                    in_c, in_c, kernel_size=k, stride=s, padding=pad, groups=in_c, bias=use_bias
                )
                channels[name] = in_c
            elif cls_name == "BatchNormalization":
                in_c = channels[parents[0]]
                self.ops[name] = nn.BatchNorm2d(in_c, eps=float(cfg.get("epsilon", 0.001)))
                channels[name] = in_c
            elif cls_name == "Dense":
                in_c = channels[parents[0]]
                out_c = int(cfg["units"])
                self.ops[name] = nn.Linear(in_c, out_c, bias=bool(cfg.get("use_bias", True)))
                channels[name] = out_c
            else:
                channels[name] = channels[parents[0]]

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, 1], last_conv_features [B, 1280, 7, 7])."""
        tensors: dict[str, torch.Tensor] = {}
        last_conv_features: torch.Tensor | None = None

        for name, cls_name, cfg in self.layer_meta:
            parents = self.inbounds[name]
            if cls_name == "InputLayer":
                tensors[name] = x
            elif cls_name == "Conv2D":
                inp = tensors[parents[0]]
                if tuple(cfg["strides"]) == (2, 2) and cfg["padding"] == "same":
                    inp = F.pad(inp, (0, 1, 0, 1))
                tensors[name] = self.ops[name](inp)
            elif cls_name == "DepthwiseConv2D":
                tensors[name] = self.ops[name](tensors[parents[0]])
            elif cls_name == "BatchNormalization":
                tensors[name] = self.ops[name](tensors[parents[0]])
            elif cls_name == "ReLU":
                max_val = float(cfg.get("max_value", 6.0) or 6.0)
                out = torch.clamp(F.relu(tensors[parents[0]]), max=max_val)
                tensors[name] = out
                if name == "out_relu":
                    last_conv_features = out
            elif cls_name == "ZeroPadding2D":
                (top, bottom), (left, right) = cfg["padding"]
                tensors[name] = F.pad(tensors[parents[0]], (left, right, top, bottom))
            elif cls_name == "Add":
                tensors[name] = tensors[parents[0]] + tensors[parents[1]]
            elif cls_name == "GlobalAveragePooling2D":
                tensors[name] = tensors[parents[0]].mean(dim=(2, 3))
            elif cls_name == "Dropout":
                tensors[name] = tensors[parents[0]]
            elif cls_name == "Dense":
                tensors[name] = self.ops[name](tensors[parents[0]])

        logits = tensors[self.layer_meta[-1][0]]
        if last_conv_features is None:
            raise RuntimeError("Expected 'out_relu' feature map in KerasMobileNetV2")
        return logits, last_conv_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return torch.sigmoid(logits)


def convert_keras_to_pytorch(keras_path: str | Path, output_pth_path: str | Path) -> Path:
    """Extract config + HDF5 weights from a .keras archive and save a PyTorch checkpoint."""
    keras_path = Path(keras_path)
    output_pth_path = Path(output_pth_path)

    with zipfile.ZipFile(keras_path, "r") as kz:
        cfg = json.loads(kz.read("config.json"))
        h5_bytes = kz.read("model.weights.h5")

    layers_cfg = cfg["config"]["layers"]
    model = KerasMobileNetV2(layers_cfg)
    mapped = _build_h5_layer_name_map(layers_cfg)

    with h5py.File(io.BytesIO(h5_bytes), "r") as h5:
        for layer, h5_name in mapped:
            cls_name = layer["class_name"]
            name = layer["config"]["name"]
            if cls_name == "Conv2D":
                w = h5["layers"][h5_name]["vars"]["0"][:]  # (H, W, in_C, out_C)
                model.ops[name].weight.data.copy_(torch.from_numpy(np.transpose(w, (3, 2, 0, 1))))
                if "1" in h5["layers"][h5_name]["vars"]:
                    b = h5["layers"][h5_name]["vars"]["1"][:]
                    model.ops[name].bias.data.copy_(torch.from_numpy(b))
            elif cls_name == "DepthwiseConv2D":
                w = h5["layers"][h5_name]["vars"]["0"][:]  # (H, W, in_C, 1)
                model.ops[name].weight.data.copy_(torch.from_numpy(np.transpose(w, (2, 3, 0, 1))))
                if "1" in h5["layers"][h5_name]["vars"]:
                    b = h5["layers"][h5_name]["vars"]["1"][:]
                    model.ops[name].bias.data.copy_(torch.from_numpy(b))
            elif cls_name == "BatchNormalization":
                v = h5["layers"][h5_name]["vars"]
                model.ops[name].weight.data.copy_(torch.from_numpy(v["0"][:]))
                model.ops[name].bias.data.copy_(torch.from_numpy(v["1"][:]))
                model.ops[name].running_mean.data.copy_(torch.from_numpy(v["2"][:]))
                model.ops[name].running_var.data.copy_(torch.from_numpy(v["3"][:]))
            elif cls_name == "Dense":
                v = h5["layers"][h5_name]["vars"]
                w = v["0"][:]  # (in_f, out_f)
                b = v["1"][:]
                model.ops[name].weight.data.copy_(torch.from_numpy(w.T))
                model.ops[name].bias.data.copy_(torch.from_numpy(b))

    output_pth_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layers_cfg": layers_cfg, "state_dict": model.state_dict()}, output_pth_path)
    return output_pth_path


def _extract_top_regions(heatmap: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
    """Extract normalised (x0, y0, x1, y1) bounding boxes from a 2D attribution map."""
    h, w = heatmap.shape
    grid_n = 7
    cell_h = h / grid_n
    cell_w = w / grid_n

    cells: list[tuple[float, int, int]] = []
    for r in range(grid_n):
        for c in range(grid_n):
            y0, y1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
            x0, x1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
            val = float(heatmap[y0:y1, x0:x1].mean())
            cells.append((val, r, c))

    # Pick strongest positive cells and optionally strongest negative cell for contrast
    pos_cells = sorted([c for c in cells if c[0] > 0], key=lambda x: -x[0])
    neg_cells = sorted([c for c in cells if c[0] < 0], key=lambda x: x[0])

    selected: list[tuple[float, int, int]] = pos_cells[:top_k]
    if not selected:
        selected = sorted(cells, key=lambda x: -abs(x[0]))[:top_k]
    elif neg_cells and len(selected) < top_k:
        selected.append(neg_cells[0])

    regions: list[dict[str, Any]] = []
    for val, r, c in selected:
        x0 = max(0.0, round(c / grid_n, 4))
        y0 = max(0.0, round(r / grid_n, 4))
        x1 = min(1.0, round((c + 1) / grid_n, 4))
        y1 = min(1.0, round((r + 1) / grid_n, 4))
        if x1 > x0 and y1 > y0:
            regions.append({"bbox": (x0, y0, x1, y1), "shap_value": float(val)})
    return regions


class ChestPredictor:
    """Chest X-ray Pneumonia vs Normal classifier with Grad-CAM spatial attribution."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        keras_fallback_path: str | Path | None = None,
        run_info_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt_path = Path(checkpoint_path)

        if not ckpt_path.exists() and keras_fallback_path and Path(keras_fallback_path).exists():
            convert_keras_to_pytorch(keras_fallback_path, ckpt_path)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = KerasMobileNetV2(ckpt["layers_cfg"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

        self.image_size = 224
        self.default_threshold = 0.5593  # Youden threshold from validation set
        self.metrics: dict[str, Any] = {}
        if run_info_path and Path(run_info_path).exists():
            info = json.loads(Path(run_info_path).read_text(encoding="utf-8"))
            self.default_threshold = float(info.get("thresholds_chosen_on_validation", {}).get("youden", 0.5593))
            self.metrics = info

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
        arr = (arr / 127.5) - 1.0  # MobileNetV2 preprocess_input [-1, 1]
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(self.device)
        return tensor

    @torch.inference_mode()
    def predict(self, image: Image.Image, threshold: float | None = None) -> dict[str, Any]:
        th = self.default_threshold if threshold is None else float(threshold)
        tensor = self._preprocess(image)
        logits, _ = self.model.forward_with_features(tensor)
        pneumonia_prob = float(torch.sigmoid(logits)[0, 0].item())
        normal_prob = float(1.0 - pneumonia_prob)
        predicted_class = "Pneumonia" if pneumonia_prob >= th else "No Finding"

        return {
            "modality": "chest",
            "model_name": "MobileNetV2-ChestXray",
            "model_version": "1.0",
            "threshold": th,
            "predicted_class": predicted_class,
            "pneumonia_probability": pneumonia_prob,
            "class_probabilities": {
                "Pneumonia": pneumonia_prob,
                "Normal": normal_prob,
            },
            "scores": [
                {"label": "Pneumonia", "probability": pneumonia_prob},
                {"label": "No Finding", "probability": normal_prob},
            ],
        }

    def explain(self, image: Image.Image, label: str = "Pneumonia") -> dict[str, Any]:
        """Compute Grad-CAM attribution on the final conv feature map (7x7x1280)."""
        tensor = self._preprocess(image).requires_grad_(True)
        self.model.zero_grad(set_to_none=True)

        logits, features = self.model.forward_with_features(tensor)
        features.retain_grad()

        target = logits[0, 0] if label.lower() != "no finding" else -logits[0, 0]
        target.backward()

        grads = features.grad[0].detach().cpu().numpy()       # (1280, 7, 7)
        acts = features[0].detach().cpu().numpy()             # (1280, 7, 7)
        weights = grads.mean(axis=(1, 2), keepdims=True)      # (1280, 1, 1)
        cam = np.sum(weights * acts, axis=0)                  # (7, 7)

        # Preserve signed contributions so red=supports, blue=argues against; fall back if flat
        if np.allclose(cam, 0):
            cam = np.maximum(acts.mean(axis=0), 0.0)

        max_abs = float(np.abs(cam).max()) or 1.0
        cam_norm = cam / max_abs
        regions = _extract_top_regions(cam_norm, top_k=3)

        return {
            "label": label,
            "method": "grad-cam",
            "heatmap": cam_norm,
            "regions": regions,
        }

"""Grad-CAM (Gradient-weighted Class Activation Mapping) for EcoVision AI.

Generates visual explanations targeting the final convolutional block (layer4
for ResNet18) without altering normal inference_mode() prediction paths.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.models.model import WasteClassifier


def _encode_rgb_to_png_data_url(rgb_array: np.ndarray) -> str:
    """Encode an RGB uint8 NumPy array into a base64 PNG data URL."""
    img = Image.fromarray(rgb_array, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def resolve_target_layer(model: WasteClassifier) -> tuple[str, nn.Module]:
    """Resolve the final convolutional layer for supported architectures."""
    if model.arch == "resnet18" and hasattr(model.backbone, "layer4"):
        return "layer4", model.backbone.layer4
    if hasattr(model.backbone, "features"):
        features = list(model.backbone.features.children())
        if features:
            return f"features[{len(features) - 1}]", features[-1]
    raise ValueError(f"Cannot resolve Grad-CAM target layer for architecture '{model.arch}'.")


class GradCAMExplainer:
    """Computes Grad-CAM heatmaps and overlays with guaranteed hook cleanup."""

    def __init__(
        self,
        model: WasteClassifier,
        target_layer: nn.Module | None = None,
        layer_name: str | None = None,
    ) -> None:
        self.model = model
        if target_layer is None:
            resolved_name, resolved_layer = resolve_target_layer(model)
            self.layer_name = layer_name or resolved_name
            self.target_layer = resolved_layer
        else:
            self.layer_name = layer_name or "custom_layer"
            self.target_layer = target_layer

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_image: Image.Image,
        target_class_idx: int | None = None,
        overlay_alpha: float = 0.42,
    ) -> dict[str, Any]:
        """Compute Grad-CAM heatmap and overlay for a single [1, 3, H, W] input tensor."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected [1, 3, H, W] tensor, got {tuple(input_tensor.shape)}")

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            activations.append(output.detach())

        def backward_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_output and grad_output[0] is not None:
                gradients.append(grad_output[0].detach())

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

        try:
            with torch.enable_grad():
                tensor_with_grad = input_tensor.detach().clone().requires_grad_(True)
                logits = self.model(tensor_with_grad)
                probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu()

                if target_class_idx is None:
                    chosen_idx = int(torch.argmax(probs).item())
                else:
                    chosen_idx = int(target_class_idx)
                    if not 0 <= chosen_idx < logits.size(1):
                        raise ValueError(f"target_class_idx {chosen_idx} out of range")

                score = logits[0, chosen_idx]
                score.backward()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        act = activations[0]  # [1, C, h, w]
        grad = gradients[0]  # [1, C, h, w]
        weights = grad.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * act).sum(dim=1).squeeze(0)  # [h, w]
        cam = F.relu(cam).cpu().numpy().astype(np.float32)

        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam, dtype=np.float32)

        orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = orig_rgb.shape[:2]

        cam_resized = cv2.resize(cam_norm, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0).astype(np.float32)

        heatmap_uint8 = np.uint8(np.round(cam_resized * 255.0))
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
        overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0.0)

        return {
            "target_layer": self.layer_name,
            "target_class_idx": chosen_idx,
            "probabilities": probs.tolist(),
            "heatmap": cam_resized,
            "heatmap_shape": [orig_h, orig_w],
            "heatmap_min": float(cam_resized.min()),
            "heatmap_max": float(cam_resized.max()),
            "original_image": _encode_rgb_to_png_data_url(orig_rgb),
            "heatmap_image": _encode_rgb_to_png_data_url(heatmap_rgb),
            "overlay_image": _encode_rgb_to_png_data_url(overlay_rgb),
        }

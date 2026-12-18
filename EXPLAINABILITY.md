# EcoVision AI — Grad-CAM Explainability Guide

## 1. What Is Grad-CAM?
**Grad-CAM (Gradient-weighted Class Activation Mapping)** is a post-hoc visual explanation technique for convolutional neural networks. It highlights the spatial regions of an input image that contributed most strongly to the model's predicted class score.

---

## 2. How EcoVision AI Computes Grad-CAM

Implemented in [src/inference/gradcam.py](src/inference/gradcam.py) (`GradCAMExplainer`):

1. **Separate Gradient-Enabled Path:** Ordinary predictions run inside `torch.inference_mode()` for speed and low memory usage. Grad-CAM runs only on user request via `explain_pil()` / `POST /api/explain` using `torch.enable_grad()` while keeping `model.eval()` deterministic.
2. **Target Layer (`layer4`):** EcoVision AI targets `backbone.layer4` — the final convolutional residual block of ResNet18. Earlier layers capture low-level edges/textures, whereas `layer4` retains high-level semantic features (`512` channels at `7×7` spatial resolution) right before global average pooling.
3. **Forward & Backward Hooks:**
   - A forward hook captures the `layer4` activation tensor `A` (`[1, 512, 7, 7]`).
   - `register_full_backward_hook` captures the gradient of the predicted class logit `y^c` with respect to `layer4` (`d y^c / d A`).
   - Hooks are registered inside a `try ... finally` block and removed immediately after computation (`handle.remove()`), followed by `model.zero_grad(set_to_none=True)`.
4. **Channel Weighting & ReLU:**
   - Gradients are globally average-pooled across spatial dimensions to obtain per-channel importance weights `alpha_k`.
   - The weighted sum `sum_k(alpha_k * A_k)` is passed through `ReLU` so only features with positive influence on the predicted class are retained.
5. **Normalization & Overlay:**
   - The map is min-max normalized to `[0.0, 1.0]` (falling back to all zeros for constant maps) without artificial amplification.
   - It is resized via bicubic interpolation (`cv2.INTER_CUBIC`) to match the original image dimensions `(W, H)`, color-mapped using `cv2.COLORMAP_JET`, and blended onto the original RGB image (`alpha = 0.42`).

---

## 3. Interpreting the Visualization
- **Warm colors (red / orange / yellow):** Regions with stronger positive activation for the predicted waste category.
- **Cool colors (blue / dark):** Regions with weak or negligible contribution to that class score.

---

## 4. Limitations of Grad-CAM
- **Coarse Spatial Resolution:** `layer4` produces a `7×7` feature map upsampled to the original image size; highlighted regions are approximate, not exact pixel-level object boundaries.
- **Correlation, Not Proof:** Grad-CAM shows which regions correlated with the class logit; it does not prove human-like causal reasoning or guarantee that the model relies on physically meaningful cues in every case.
- **CPU Overhead:** Because Grad-CAM requires a backward pass and PNG encoding (~160 ms on CPU vs. ~37 ms for normal inference), it is triggered on demand rather than on every live webcam frame.

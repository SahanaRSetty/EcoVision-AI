"""Consistent image decoding and preprocessing for EcoVision AI inference."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.preprocessing import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, get_eval_transform


class InvalidImageError(ValueError):
    """Raised when an uploaded image or webcam frame is empty, unreadable, or invalid."""


def decode_image_bytes(data: bytes) -> Image.Image:
    """Validate and decode raw image bytes into an RGB PIL Image."""
    if not data:
        raise InvalidImageError("Empty image payload provided.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = img.convert("RGB")
            rgb.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Corrupted or unsupported image data: {exc}") from exc

    if rgb.width < 1 or rgb.height < 1:
        raise InvalidImageError(f"Invalid image dimensions: {rgb.width}x{rgb.height}")
    return rgb


def decode_image_path(path: str | Path) -> Image.Image:
    """Load and validate an image file from disk into an RGB PIL Image."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InvalidImageError(f"Image file not found: {p}")
    return decode_image_bytes(p.read_bytes())


def decode_webcam_frame(frame: np.ndarray, is_bgr: bool = True) -> Image.Image:
    """Validate and convert an OpenCV/NumPy webcam frame into an RGB PIL Image."""
    if not isinstance(frame, np.ndarray):
        raise InvalidImageError("Webcam frame must be a numpy.ndarray.")
    if frame.size == 0 or frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise InvalidImageError(f"Invalid webcam frame shape: {getattr(frame, 'shape', None)}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise InvalidImageError(f"Invalid webcam frame dimensions: {frame.shape[:2]}")

    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    if frame.shape[2] == 4:
        rgb_arr = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB)
    else:
        rgb_arr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if is_bgr else frame

    return Image.fromarray(rgb_arr, mode="RGB")


def preprocess_pil_image(
    image: Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Apply deterministic evaluation preprocessing and return a [1, 3, H, W] tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    transform = get_eval_transform(image_size=image_size, mean=mean, std=std)
    tensor = transform(image)
    return tensor.unsqueeze(0)

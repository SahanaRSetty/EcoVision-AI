"""Deterministic preprocessing utilities for EcoVision AI.

Shared by dataset evaluation, test evaluation, and inference pipelines so that
validation, testing, uploaded images, and webcam frames use identical transforms.
"""

from __future__ import annotations

from torchvision import transforms

DEFAULT_IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_eval_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Return deterministic preprocessing transform for validation, testing, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

"""Transfer-learning model definitions for EcoVision AI."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
)


class WasteClassifier(nn.Module):
    """Transfer-learning waste classifier with configurable backbone freezing."""

    def __init__(
        self,
        arch: str = "resnet18",
        num_classes: int = 6,
        pretrained: bool = True,
        dropout: float = 0.2,
        freeze_backbone: bool = False,
        unfreeze_last_n_blocks: int | None = None,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        self.num_classes = num_classes
        self.dropout_p = dropout

        if self.arch == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = self._build_head(in_features, num_classes, dropout)
            self._head_attr = "fc"
        elif self.arch == "mobilenet_v3_large":
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_large(weights=weights)
            in_features = self.backbone.classifier[0].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(256, num_classes),
            )
            self._head_attr = "classifier"
        elif self.arch == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = self._build_head(in_features, num_classes, dropout)
            self._head_attr = "classifier"
        else:
            raise ValueError(
                f"Unsupported architecture '{arch}'. Supported: resnet18, mobilenet_v3_large, efficientnet_b0"
            )

        self.configure_freezing(
            freeze_backbone=freeze_backbone,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
        )

    @staticmethod
    def _build_head(in_features: int, num_classes: int, dropout: float) -> nn.Sequential:
        """Create and initialize only the new classification head."""
        head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        for module in head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        return head

    def configure_freezing(
        self,
        freeze_backbone: bool = False,
        unfreeze_last_n_blocks: int | None = None,
    ) -> None:
        """Configure which backbone layers are frozen vs trainable.

        The classification head is always kept trainable.
        """
        if not freeze_backbone and unfreeze_last_n_blocks is None:
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        # Freeze everything first, then unfreeze head and optional last blocks.
        for param in self.backbone.parameters():
            param.requires_grad = False

        head = getattr(self.backbone, self._head_attr)
        for param in head.parameters():
            param.requires_grad = True

        if unfreeze_last_n_blocks is not None and unfreeze_last_n_blocks > 0:
            if self.arch == "resnet18":
                blocks = [
                    self.backbone.layer1,
                    self.backbone.layer2,
                    self.backbone.layer3,
                    self.backbone.layer4,
                ]
                for block in blocks[-unfreeze_last_n_blocks:]:
                    for param in block.parameters():
                        param.requires_grad = True
            elif hasattr(self.backbone, "features"):
                feature_blocks = list(self.backbone.features.children())
                for block in feature_blocks[-unfreeze_last_n_blocks:]:
                    for param in block.parameters():
                        param.requires_grad = True

    def count_parameters(self) -> tuple[int, int]:
        """Return (total_parameters, trainable_parameters)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

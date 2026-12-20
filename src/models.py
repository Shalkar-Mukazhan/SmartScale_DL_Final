"""The two networks compared in this project.

1. SmallCNN   - a 4-block convolutional network trained from scratch.
2. ResNet-18  - torchvision ResNet-18, ImageNet weights, new 5-class output layer.

Both return raw logits (no softmax). The softmax is applied by the loss function
(CrossEntropyLoss) during training and explicitly in the evaluation code.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from src.utils import NUM_CLASSES


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv 3x3 (padding 1 keeps height/width) -> BatchNorm -> ReLU -> MaxPool 2x2 (halves them).

    bias=False because BatchNorm directly afterwards adds its own learnable shift (beta),
    so a convolution bias would be redundant.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallCNN(nn.Module):
    """Input 3x224x224 -> 32x112x112 -> 64x56x56 -> 128x28x28 -> 256x14x14 -> 5 logits."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),       # block 1
            conv_block(32, 64),      # block 2
            conv_block(64, 128),     # block 3
            conv_block(128, 256),    # block 4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # 256x14x14 -> 256x1x1 (average of each feature map)
            nn.Flatten(),                       # -> vector of 256 numbers
            nn.Dropout(dropout),                # randomly zeroes features during training only
            nn.Linear(256, num_classes),        # -> 5 logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """ResNet-18 with a new final layer. All layers stay trainable (full fine-tuning).

    pretrained=True downloads/loads the ImageNet weights (IMAGENET1K_V1) - only used
    for the real training runs. pretrained=False gives random weights (architecture tests).
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)     # 512 -> 5, newly initialised
    return model


def build_model(name: str, pretrained: bool = False, dropout: float = 0.3) -> nn.Module:
    """Create a model from its config name ('small_cnn' or 'resnet18')."""
    if name == "small_cnn":
        return SmallCNN(dropout=dropout)
    if name == "resnet18":
        return build_resnet18(pretrained=pretrained)
    raise ValueError(f"unknown model name: {name}")
